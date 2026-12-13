//! Training driver.

pub mod eval;
pub mod telemetry;

use anyhow::{bail, Context, Result};
use candle_core::{Device, Tensor};
use candle_nn::{AdamW, Optimizer, ParamsAdamW, VarBuilder, VarMap};
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::path::Path;
use std::sync::mpsc::sync_channel;
use std::time::Instant;

use crate::checkpoint;
use crate::config::{ModelConfig, TrainConfig};
use crate::data::{column_stats, fmeta_stats, HostBatch, LoadOptions, ManifestEntry, TraceData};
use crate::loss::{bag_max, bce_with_logits, listwise, pairwise};
use crate::model::{parameter_count, TraceScoreModel, DTYPE};

/// Training steps per line of `steps.tsv`.
const LOG_EVERY: usize = 100;

/// Batches of whole pair groups, about `size` windows each.
fn group_batches(groups: &[u32], data: &TraceData, size: usize) -> Vec<Vec<u32>> {
    let mut out = Vec::new();
    let mut cur = Vec::with_capacity(size + 64);
    for &g in groups {
        cur.extend_from_slice(&data.groups[g as usize]);
        if cur.len() >= size {
            out.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

/// Normalisation statistics from a sample of training rows.
fn fit_config(
    data: &TraceData,
    train_groups: &[u32],
    arch: &str,
    drop_scalars: &[String],
    rng: &mut ChaCha8Rng,
) -> Result<ModelConfig> {
    let mut sample: Vec<u32> = train_groups
        .iter()
        .flat_map(|&g| data.groups[g as usize].iter().copied())
        .collect();
    sample.shuffle(rng);
    sample.truncate(50_000);
    let b = data.batch(&sample, None, rng);
    let (k, r) = (data.scalar_names.clone(), data.run_names.clone());
    let mut cfg = ModelConfig::named(arch, k, r)
        .with_context(|| format!("unknown architecture {arch:?} (small, tiny, base)"))?;
    (cfg.scalar_mean, cfg.scalar_inv_std) = column_stats(&b.scalars, b.k, Some(&data.scalar_names));
    for (c, name) in data.scalar_names.iter().enumerate() {
        if drop_scalars.contains(name) {
            (cfg.scalar_mean[c], cfg.scalar_inv_std[c]) = (0.0, 0.0);
            log::info!("scalar {name} dropped");
        }
    }
    (cfg.fmeta_mean, cfg.fmeta_inv_std) = fmeta_stats(&b.fmeta);
    // Early dumps carry almost no MS1 signal. A branch trained on zeros would map real MS1 at
    // inference to untrained outputs, so it is switched off.
    let ms1_nonzero = b.ms1.iter().filter(|&&v| v > 0.0).count() as f64 / b.ms1.len().max(1) as f64;
    if ms1_nonzero < 0.01 {
        cfg.ms1_scale = 0.0;
        log::warn!(
            "MS1 input off: only {:.3} % of the sampled MS1 values are above 0",
            100.0 * ms1_nonzero
        );
    }
    // Run descriptors: one row per run, not per window, so large runs do not dominate.
    let runs: Vec<f32> = data
        .runs
        .iter()
        .flat_map(|r| r.run.iter().copied())
        .collect();
    (cfg.run_mean, cfg.run_inv_std) = column_stats(&runs, data.run_names.len(), None);
    Ok(cfg)
}

fn labels_and_groups(b: &HostBatch, device: &Device) -> candle_core::Result<(Tensor, Tensor)> {
    Ok((
        Tensor::from_slice(&b.label, b.n, device)?,
        Tensor::from_slice(&b.group, b.n, device)?,
    ))
}

/// Bag objective of a batch: bag BCE (target 1, decoy 0), the pairwise target-over-decoy term of
/// each pair group and the in-bag listwise term (the positive window among its bag's windows).
/// Returns (bag BCE + pairwise, in-bag listwise).
fn bag_loss(b: &HostBatch, logit: &Tensor, device: &Device) -> Result<(Tensor, Tensor)> {
    let mut members: Vec<Vec<u32>> = vec![Vec::new(); b.bags];
    for (i, &bag) in b.bag.iter().enumerate() {
        members[bag as usize].push(i as u32);
    }
    let k = members.iter().map(Vec::len).max().unwrap_or(1);
    let mut index = vec![b.n as u32; b.bags * k];
    for (j, m) in members.iter().enumerate() {
        index[j * k..j * k + m.len()].copy_from_slice(m);
    }
    let index = Tensor::from_vec(index, (b.bags, k), device)?;
    let bag_logit = bag_max(logit, &index)?;
    let target = Tensor::from_slice(&b.bag_target, b.bags, device)?;
    let mut by_group: Vec<(Vec<u32>, Vec<u32>)> = vec![(Vec::new(), Vec::new()); b.groups];
    for (j, (&t, &g)) in b.bag_target.iter().zip(&b.bag_group).enumerate() {
        let side = &mut by_group[g as usize];
        if t > 0.5 { side.0.push(j as u32) } else { side.1.push(j as u32) }
    }
    let (mut ti, mut di) = (Vec::new(), Vec::new());
    for (ts, ds) in &by_group {
        for &t in ts {
            for &d in ds {
                ti.push(t);
                di.push(d);
            }
        }
    }
    let mut loss = bce_with_logits(&bag_logit, &target)?;
    if !ti.is_empty() {
        let n = ti.len();
        let (ti, di) = (Tensor::from_vec(ti, n, device)?, Tensor::from_vec(di, n, device)?);
        loss = (loss + pairwise(&bag_logit, &ti, &di)?)?;
    }
    let label = Tensor::from_slice(&b.label, b.n, device)?;
    let bag = Tensor::from_slice(&b.bag, b.n, device)?;
    Ok((loss, listwise(logit, &label, &bag, b.bags)?))
}

/// Trains on `train` (with a group-wise validation share for early stopping) and writes the best
/// checkpoint to `out/best`, a `train_log.tsv` and `train_config.json`.
pub fn train(
    entries: &[ManifestEntry],
    out: &Path,
    tc: &TrainConfig,
    device: &Device,
) -> Result<()> {
    std::fs::create_dir_all(out)?;
    std::fs::write(
        out.join("train_config.json"),
        serde_json::to_vec_pretty(tc)?,
    )?;
    let t0 = Instant::now();
    let bag_objective = match tc.objective.as_str() {
        "window" => false,
        "bag" => true,
        o => bail!("unknown objective {o:?} (window, bag)"),
    };
    let opts = LoadOptions {
        keep_unlabelled: bag_objective,
        extra_scalars: tc.extra_scalars.clone(),
        fill_gaps: tc.fill_gaps,
    };
    let data = TraceData::load(entries, &opts)?;
    if data.positives() == 0 {
        bail!("no positive windows in the training manifests");
    }
    let mut rng = ChaCha8Rng::seed_from_u64(tc.seed);
    let mut groups: Vec<u32> = (0..data.groups.len() as u32).collect();
    groups.shuffle(&mut rng);
    let n_val = ((groups.len() as f64) * tc.validation_share).round() as usize;
    let (val_groups, train_groups) = groups.split_at(n_val);
    let val_rows: Vec<u32> = val_groups
        .iter()
        .flat_map(|&g| data.groups[g as usize].iter().copied())
        .collect();
    log::info!(
        "loaded {} runs, {} windows ({} positive), {} pair groups ({} validation) in {:.0} s",
        data.runs.len(),
        data.examples.len(),
        data.positives(),
        data.groups.len(),
        n_val,
        t0.elapsed().as_secs_f64()
    );

    let mut cfg = fit_config(&data, train_groups, &tc.arch, &tc.drop_scalars, &mut rng)?;
    cfg.fill_gaps = tc.fill_gaps;
    let varmap = VarMap::new();
    let model = TraceScoreModel::new(cfg.clone(), VarBuilder::from_varmap(&varmap, DTYPE, device))?;
    log::info!("model parameters: {}", parameter_count(&varmap));
    let mut opt = AdamW::new(
        varmap.all_vars(),
        ParamsAdamW {
            lr: tc.learning_rate,
            weight_decay: tc.weight_decay,
            ..Default::default()
        },
    )?;

    let steps_per_epoch = (data.examples.len() - val_rows.len()).div_ceil(tc.batch);
    let total_steps = (steps_per_epoch * tc.epochs).max(1);
    let lr_at = |step: usize| {
        if step < tc.warmup_steps {
            tc.learning_rate * (step + 1) as f64 / tc.warmup_steps as f64
        } else {
            let p = (step - tc.warmup_steps) as f64
                / (total_steps.saturating_sub(tc.warmup_steps)).max(1) as f64;
            tc.learning_rate * 0.5 * (1.0 + (std::f64::consts::PI * p.min(1.0)).cos())
        }
    };

    let mut log_file = std::fs::File::create(out.join("train_log.tsv"))?;
    let mut steps_file = std::fs::File::create(out.join("steps.tsv"))?;
    use std::io::Write;
    writeln!(
        log_file,
        "epoch\tsteps\tloss\tbce\tlistwise\tval_auc\tseconds\tval_bce\tval_top1\tval_decoy_win\tval_tdc"
    )?;
    writeln!(steps_file, "step\tepoch\tloss\tbce\tlistwise\tlr\tsteps_per_s")?;
    // Fixed validation groups for the telemetry examples.
    let picks = telemetry::picks(&data, val_groups, 8);
    let (mut best, mut since_best, mut step, mut skipped) =
        (f64::NEG_INFINITY, 0usize, 0usize, 0usize);
    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .clamp(2, 16);
    for epoch in 0..tc.epochs {
        let te = Instant::now();
        let mut order = train_groups.to_vec();
        order.shuffle(&mut rng);
        let batches = group_batches(&order, &data, tc.batch);
        let epoch_seed: u64 = rng.r#gen();
        let (mut sum, mut sum_bce, mut sum_list, mut count) = (0.0f64, 0.0f64, 0.0f64, 0usize);
        // Running sums for steps.tsv (one line every LOG_EVERY steps).
        let (mut w_loss, mut w_bce, mut w_list, mut w_n, mut w_t) =
            (0.0f64, 0.0f64, 0.0f64, 0usize, Instant::now());
        let next = std::sync::atomic::AtomicUsize::new(0);
        std::thread::scope(|scope| -> Result<()> {
            // Workers assemble and augment batches on the CPU while the device trains.
            let (tx, rx) = sync_channel::<HostBatch>(2 * workers);
            for _ in 0..workers {
                let tx = tx.clone();
                let (data, batches, next) = (&data, &batches, &next);
                scope.spawn(move || loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if i >= batches.len() {
                        break;
                    }
                    let mut r = ChaCha8Rng::seed_from_u64(
                        epoch_seed ^ (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15),
                    );
                    if tx
                        .send(data.batch(
                            &batches[i],
                            Some((tc.thinning_share, tc.thinning_min)),
                            &mut r,
                        ))
                        .is_err()
                    {
                        break;
                    }
                });
            }
            drop(tx);
            for b in rx {
                let (logit, _) = model.forward(&b.inputs(device)?)?;
                let (bce, list) = if bag_objective {
                    bag_loss(&b, &logit, device)?
                } else {
                    let (label, group) = labels_and_groups(&b, device)?;
                    (
                        bce_with_logits(&logit, &label)?,
                        listwise(&logit, &label, &group, b.groups)?,
                    )
                };
                let loss = (&bce + (&list * tc.listwise_weight)?)?;
                let value = loss.to_scalar::<f32>()?;
                if !value.is_finite() {
                    // One bad batch must not destroy the weights. Stop if it is not rare.
                    skipped += 1;
                    log::warn!("step {step}: non-finite loss, batch skipped ({skipped} so far)");
                    if skipped > 20 {
                        bail!("more than 20 batches with a non-finite loss");
                    }
                    continue;
                }
                opt.set_learning_rate(lr_at(step));
                opt.backward_step(&loss)?;
                step += 1;
                count += 1;
                let (b_bce, b_list) = (
                    f64::from(bce.to_scalar::<f32>()?),
                    f64::from(list.to_scalar::<f32>()?),
                );
                sum += f64::from(value);
                sum_bce += b_bce;
                sum_list += b_list;
                (w_loss, w_bce, w_list, w_n) =
                    (w_loss + f64::from(value), w_bce + b_bce, w_list + b_list, w_n + 1);
                if step % LOG_EVERY == 0 {
                    let n = w_n as f64;
                    writeln!(
                        steps_file,
                        "{step}\t{epoch}\t{:.5}\t{:.5}\t{:.5}\t{:.3e}\t{:.2}",
                        w_loss / n,
                        w_bce / n,
                        w_list / n,
                        lr_at(step - 1),
                        n / w_t.elapsed().as_secs_f64()
                    )?;
                    (w_loss, w_bce, w_list, w_n, w_t) = (0.0, 0.0, 0.0, 0, Instant::now());
                }
            }
            Ok(())
        })?;

        let mut scores = Vec::with_capacity(val_rows.len());
        for chunk in val_rows.chunks(4096) {
            let b = data.batch(chunk, None, &mut rng);
            scores.extend(eval::score(&model, &b, device)?.0);
        }
        let labels: Vec<u8> = val_rows
            .iter()
            .map(|&i| data.examples[i as usize].label)
            .collect();
        // Window AUC and BCE over labelled windows only.
        let (s_lab, y_lab): (Vec<f32>, Vec<u8>) = scores
            .iter()
            .zip(&labels)
            .filter(|&(_, &y)| y <= 1)
            .map(|(&s, &y)| (s, y))
            .unzip();
        let val_auc = eval::auc(&s_lab, &y_lab);
        let val_bce = s_lab
            .iter()
            .zip(&y_lab)
            .map(|(&x, &y)| {
                let x = f64::from(x);
                x.max(0.0) - x * f64::from(y) + (-x.abs()).exp().ln_1p()
            })
            .sum::<f64>()
            / s_lab.len().max(1) as f64;
        let (val_top1, val_decoy_win) = telemetry::group_metrics(&data, val_groups, &scores);
        let val_tdc = eval::tdc_targets(&data, val_groups, &scores, 0.01);
        let n = count.max(1) as f64;
        let line = format!(
            "{epoch}\t{step}\t{:.5}\t{:.5}\t{:.5}\t{val_auc:.5}\t{:.0}\t{val_bce:.5}\t{val_top1:.5}\t{val_decoy_win:.5}\t{val_tdc}",
            sum / n,
            sum_bce / n,
            sum_list / n,
            te.elapsed().as_secs_f64()
        );
        writeln!(log_file, "{line}")?;
        log::info!("{line}");
        steps_file.flush()?;
        // Dashboards only: a failed write must not stop training.
        if let Err(e) = telemetry::write(
            &model, &data, &val_rows, &scores, &picks, device, &out.join("telemetry"), epoch, step,
        ) {
            log::warn!("telemetry epoch {epoch}: {e}");
        }
        // The bag objective stops on validation targets at 1 % TDC, the window objective on AUC.
        let metric = if bag_objective { val_tdc as f64 } else { val_auc };
        if metric > best {
            best = metric;
            since_best = 0;
            checkpoint::save(&out.join("best"), &varmap, &cfg)?;
        } else {
            since_best += 1;
            if since_best >= tc.patience {
                log::info!("early stop after epoch {epoch}: best validation metric {best:.5}");
                break;
            }
        }
    }
    Ok(())
}
