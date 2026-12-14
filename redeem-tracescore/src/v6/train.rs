//! v6 training (tower SSL, tower supervised, library head) and prediction.

use anyhow::{Context, Result};
use candle_core::{DType, Device, Tensor};
use candle_nn::{AdamW, Optimizer, ParamsAdamW, VarBuilder, VarMap};
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::collections::HashMap;
use std::io::Write;
use std::path::Path;
use std::sync::mpsc::sync_channel;
use std::time::Instant;

use super::data::{signal_rows, Enc, Run};
use super::model::{present_frag, Cfg, Head, Inputs, Tower};
use super::{CH, K, LIBF, PRED, RTF, T, TIM, TM, TOK, TSC, WF};
use crate::loss::{bag_max, bce_with_logits, listwise, pairwise};

pub struct Opts {
    pub steps: usize,
    pub batch: usize,
    pub lr: f64,
    pub warmup: usize,
    pub seed: u64,
    pub workers: usize,
    pub eval_every: usize,
}

fn lr_at(o: &Opts, step: usize) -> f64 {
    if step < o.warmup {
        return o.lr * (step + 1) as f64 / o.warmup as f64;
    }
    let p = (step - o.warmup) as f64 / (o.steps - o.warmup).max(1) as f64;
    o.lr * (0.05 + 0.95 * 0.5 * (1.0 + (std::f64::consts::PI * p).cos()))
}

fn device() -> Device {
    Device::cuda_if_available(0).unwrap_or(Device::Cpu)
}

fn inputs(e: &Enc, dev: &Device) -> Result<Inputs> {
    let w = e.w;
    Ok(Inputs {
        tok: Tensor::from_slice(&e.tok, (w, TOK, CH, T), dev)?,
        flags: Tensor::from_slice(&e.flags, (w, TOK, TM), dev)?,
        im: Tensor::from_slice(&e.im, (w, TOK, TIM), dev)?,
        tsc: Tensor::from_slice(&e.tsc, (w, TOK, TSC), dev)?,
        coel: Tensor::from_slice(&e.coel, (w, TOK, TOK), dev)?,
        present: Tensor::from_slice(&e.present, (w, TOK), dev)?,
        lib: Tensor::from_slice(&e.lib, (w, K, LIBF), dev)?,
        rtf: Tensor::from_slice(&e.rtf, (w, RTF), dev)?,
        wf: Tensor::from_slice(&e.wf, (w, WF), dev)?,
    })
}

/// Tower and head weights live in separate var maps so the tower can be frozen.
pub struct Model {
    pub cfg: Cfg,
    pub tower: Tower,
    pub head: Head,
    pub tower_vars: VarMap,
    pub head_vars: VarMap,
}

/// `init`: checkpoint directory (tower weights; head weights too when `load_head` is set).
pub fn build(init: Option<&Path>, load_head: bool, dev: &Device) -> Result<Model> {
    let cfg: Cfg = match init {
        Some(d) => serde_json::from_slice(&std::fs::read(d.join("model.json")).context("model.json")?)?,
        None => Cfg::default(),
    };
    let mut tower_vars = VarMap::new();
    let mut head_vars = VarMap::new();
    let tower = Tower::new(cfg.clone(), VarBuilder::from_varmap(&tower_vars, DType::F32, dev))?;
    let head = Head::new(&cfg, VarBuilder::from_varmap(&head_vars, DType::F32, dev))?;
    if let Some(d) = init {
        tower_vars.load(d.join("tower.safetensors"))?;
        if load_head {
            head_vars.load(d.join("head.safetensors"))?;
        }
    }
    Ok(Model { cfg, tower, head, tower_vars, head_vars })
}

pub fn save(dir: &Path, m: &Model) -> Result<()> {
    std::fs::create_dir_all(dir)?;
    m.tower_vars.save(dir.join("tower.safetensors"))?;
    m.head_vars.save(dir.join("head.safetensors"))?;
    std::fs::write(dir.join("model.json"), serde_json::to_vec_pretty(&m.cfg)?)?;
    Ok(())
}

/// Self-supervised tower pretraining on windows with real signal.
pub fn ssl(runs: &[Run], out: &Path, o: &Opts) -> Result<()> {
    let dev = device();
    let m = build(None, false, &dev)?;
    let mut opt = AdamW::new(m.tower_vars.all_vars(), ParamsAdamW { lr: o.lr, weight_decay: 0.01, ..Default::default() })?;
    let pool: Vec<(usize, usize, usize)> = runs
        .iter()
        .enumerate()
        .flat_map(|(ri, r)| signal_rows(&r.s).into_iter().map(move |x| (ri, x as usize, x as usize)))
        .collect();
    eprintln!("ssl: {} signal windows", pool.len());
    std::fs::create_dir_all(out)?;
    let mut log = std::fs::File::create(out.join("ssl.tsv"))?;
    writeln!(log, "step\tloss\trecon\tswap\tswap_base\tlr\twindows_per_s")?;
    let t0 = Instant::now();
    std::thread::scope(|scope| -> Result<()> {
        let (tx, rx) = sync_channel::<Enc>(2 * o.workers);
        for wkr in 0..o.workers {
            let tx = tx.clone();
            let pool = &pool;
            scope.spawn(move || {
                let mut rng = ChaCha8Rng::seed_from_u64(o.seed * 1000 + wkr as u64);
                loop {
                    let rows: Vec<_> = (0..o.batch).map(|_| pool[rng.gen_range(0..pool.len())]).collect();
                    if tx.send(Enc::build(runs, &rows, true, &mut rng)).is_err() {
                        break;
                    }
                }
            });
        }
        drop(tx);
        let mut acc = [0.0f64; 4];
        for step in 0..o.steps {
            let e = rx.recv()?;
            // Constant-predictor BCE of the swap task on this batch (present fragments).
            let (mut np_, mut ns_) = (0.0f64, 0.0f64);
            for i in 0..e.w {
                for c in 0..K {
                    if e.present[i * TOK + c] > 0.0 {
                        np_ += 1.0;
                        ns_ += f64::from(e.swapped[i * K + c]);
                    }
                }
            }
            let p = (ns_ / np_.max(1.0)).clamp(1e-6, 1.0 - 1e-6);
            acc[3] += -(p * p.ln() + (1.0 - p) * (1.0 - p).ln());
            let x = inputs(&e, &dev)?;
            let w = e.w;
            let out_ = m.tower.forward(&x)?;
            let (r, s) = m.tower.ssl(
                &out_,
                &Tensor::from_slice(&e.recon, (w, K, T), &dev)?,
                &Tensor::from_slice(&e.recon_mask, (w, K, T), &dev)?,
                &Tensor::from_slice(&e.swapped, (w, K), &dev)?,
                &present_frag(&x)?,
            )?;
            let loss = ((&r * 20.0)? + &s)?;
            opt.set_learning_rate(lr_at(o, step));
            opt.backward_step(&loss)?;
            for (a, v) in acc.iter_mut().zip([&loss, &r, &s]) {
                *a += f64::from(v.to_scalar::<f32>()?);
            }
            if (step + 1) % 100 == 0 {
                let rate = ((step + 1) * o.batch) as f64 / t0.elapsed().as_secs_f64();
                writeln!(
                    log,
                    "{}\t{:.5}\t{:.5}\t{:.5}\t{:.5}\t{:.2e}\t{rate:.0}",
                    step + 1,
                    acc[0] / 100.0,
                    acc[1] / 100.0,
                    acc[2] / 100.0,
                    acc[3] / 100.0,
                    lr_at(o, step)
                )?;
                log.flush()?;
                eprintln!(
                    "ssl step {} loss {:.4} recon {:.5} swap {:.4} (constant {:.4}) {rate:.0} win/s",
                    step + 1,
                    acc[0] / 100.0,
                    acc[1] / 100.0,
                    acc[2] / 100.0,
                    acc[3] / 100.0
                );
                acc = [0.0; 4];
            }
            if (step + 1) % 5000 == 0 || step + 1 == o.steps {
                save(out, &m)?;
            }
        }
        drop(rx);
        Ok(())
    })
}

/// Bags of one run: core windows of each target and decoy precursor, per pair.
struct Bags {
    /// Positive target bags (with at least one label-1 window): (run, rows, paired decoy bag index or usize::MAX).
    pos: Vec<(usize, Vec<u32>, usize)>,
    /// Decoy bags: (run, rows).
    dec: Vec<(usize, Vec<u32>)>,
    /// Indices into `dec` of the hard pool (top 10 % decoy precursors per run by the hard score).
    hard: Vec<usize>,
}

fn bags(runs: &[Run], use_run: &dyn Fn(usize) -> bool) -> Bags {
    let mut b = Bags { pos: Vec::new(), dec: Vec::new(), hard: Vec::new() };
    for (ri, r) in runs.iter().enumerate() {
        if !use_run(ri) {
            continue;
        }
        let s = &r.s;
        let mut by: HashMap<(i64, i64), Vec<u32>> = HashMap::new();
        for row in 0..s.n {
            let [_, pair, decoy, context] = s.wid[row];
            if context == 0 {
                by.entry((pair, decoy)).or_default().push(row as u32);
            }
        }
        let mut keys: Vec<(i64, i64)> = by.keys().copied().collect();
        keys.sort_unstable();
        let mut dec_of_pair: HashMap<i64, usize> = HashMap::new();
        let mut hard_score = Vec::new();
        for &(pair, decoy) in &keys {
            if decoy != 0 {
                let rows = by[&(pair, decoy)].clone();
                let hs = rows.iter().map(|&x| r.hard.get(x as usize).copied().unwrap_or(f32::NEG_INFINITY)).fold(f32::NEG_INFINITY, f32::max);
                dec_of_pair.insert(pair, b.dec.len());
                hard_score.push((hs, b.dec.len()));
                b.dec.push((ri, rows));
            }
        }
        for &(pair, decoy) in &keys {
            if decoy == 0 {
                let rows = &by[&(pair, decoy)];
                if rows.iter().any(|&x| r.label[x as usize] == 1) {
                    b.pos.push((ri, rows.clone(), dec_of_pair.get(&pair).copied().unwrap_or(usize::MAX)));
                }
            }
        }
        if !r.hard.is_empty() {
            hard_score.sort_by(|a, c| c.0.total_cmp(&a.0));
            let take = (hard_score.len() / 10).max(1);
            b.hard.extend(hard_score[..take].iter().map(|&(_, i)| i));
        }
    }
    b
}

const BAG_CAP: usize = 12;

/// A training batch: rows (run, row, library row) and the bag structure.
struct Batch {
    enc: Enc,
    label: Vec<f32>,
    bag: Vec<u32>,
    bag_target: Vec<f32>,
}

/// `np` positive target bags with their decoys, `nh` hard and `nr` random decoy bags, and with `mismatch` one
/// mismatched-library copy of each positive bag's consensus window (a decoy-like bag).
fn batch(runs: &[Run], b: &Bags, np: usize, nh: usize, nr: usize, mismatch: bool, rng: &mut impl Rng) -> Batch {
    let mut rows = Vec::new();
    let (mut label, mut bag, mut bag_target) = (Vec::new(), Vec::new(), Vec::new());
    let mut push_bag = |run: usize, members: &[u32], target: bool, rows: &mut Vec<(usize, usize, usize)>, rng: &mut dyn rand::RngCore| {
        let r = &runs[run];
        let (mut keep, mut rest): (Vec<u32>, Vec<u32>) = members.iter().partition(|&&x| target && r.label[x as usize] == 1);
        keep.truncate(BAG_CAP);
        rest.shuffle(rng);
        rest.truncate(BAG_CAP - keep.len());
        let id = bag_target.len() as u32;
        bag_target.push(if target { 1.0 } else { 0.0 });
        for x in keep.into_iter().chain(rest) {
            rows.push((run, x as usize, x as usize));
            label.push(if target && r.label[x as usize] == 1 { 1.0 } else { 0.0 });
            bag.push(id);
        }
    };
    let mut cons = Vec::new();
    for _ in 0..np {
        let (run, members, d) = &b.pos[rng.gen_range(0..b.pos.len())];
        push_bag(*run, members, true, &mut rows, rng);
        if *d != usize::MAX {
            let (dr, dm) = &b.dec[*d];
            push_bag(*dr, dm, false, &mut rows, rng);
        }
        if let Some(&c) = members.iter().find(|&&x| runs[*run].label[x as usize] == 1) {
            cons.push((*run, c as usize));
        }
    }
    for i in 0..nh + nr {
        let d = if i < nh && !b.hard.is_empty() { b.hard[rng.gen_range(0..b.hard.len())] } else { rng.gen_range(0..b.dec.len()) };
        let (dr, dm) = &b.dec[d];
        push_bag(*dr, dm, false, &mut rows, rng);
    }
    if mismatch && cons.len() >= 2 {
        for i in 0..cons.len() {
            let (run, row) = cons[i];
            // Library of another consensus window of the same run (falls back to any other).
            let other = (0..cons.len()).filter(|&j| j != i && cons[j].0 == run).collect::<Vec<_>>();
            let Some(&j) = other.choose(rng) else { continue };
            rows.push((run, row, cons[j].1));
            label.push(0.0);
            bag.push(bag_target.len() as u32);
            bag_target.push(0.0);
        }
    }
    let enc = Enc::build(runs, &rows, false, rng);
    Batch { enc, label, bag, bag_target }
}

/// Bag BCE (max window logit) + global pairwise (every positive target bag above every decoy bag) + 0.5 in-bag
/// listwise of the positive bags.
fn objective(b: &Batch, logit: &Tensor, dev: &Device) -> Result<Tensor> {
    let n = b.label.len();
    let bags = b.bag_target.len();
    let mut members: Vec<Vec<u32>> = vec![Vec::new(); bags];
    for (i, &g) in b.bag.iter().enumerate() {
        members[g as usize].push(i as u32);
    }
    let k = members.iter().map(Vec::len).max().unwrap_or(1).max(1);
    let mut index = vec![n as u32; bags * k];
    for (j, m) in members.iter().enumerate() {
        index[j * k..j * k + m.len()].copy_from_slice(m);
    }
    let bag_logit = bag_max(logit, &Tensor::from_vec(index, (bags, k), dev)?)?;
    let mut loss = bce_with_logits(&bag_logit, &Tensor::from_slice(&b.bag_target, bags, dev)?)?;
    let pos: Vec<u32> = (0..bags).filter(|&j| b.bag_target[j] > 0.5).map(|j| j as u32).collect();
    let neg: Vec<u32> = (0..bags).filter(|&j| b.bag_target[j] < 0.5).map(|j| j as u32).collect();
    let (mut ti, mut di) = (Vec::new(), Vec::new());
    for &t in &pos {
        for &d in &neg {
            ti.push(t);
            di.push(d);
        }
    }
    if !ti.is_empty() {
        let m = ti.len();
        loss = (loss + pairwise(&bag_logit, &Tensor::from_vec(ti, m, dev)?, &Tensor::from_vec(di, m, dev)?)?)?;
    }
    let list = listwise(logit, &Tensor::from_slice(&b.label, n, dev)?, &Tensor::from_slice(&b.bag, n, dev)?, bags)?;
    Ok((loss + (list * 0.5)?)?)
}

fn fold_of(stem: &Path, folds: u64) -> u64 {
    let name = stem.file_name().unwrap().to_string_lossy();
    let mut h: u64 = 1469598103934665603;
    for c in name.bytes() {
        h = (h ^ u64::from(c)).wrapping_mul(1099511628211);
    }
    h % folds
}

/// `stage`: "tower" trains the tower (signal logit) from `init` (SSL checkpoint, or `none` for random weights); "head" freezes the tower and trains the
/// library head and fusion (fused logit + 0.5 library logit, with mismatched-library negatives). `holdout`: train only on
/// runs whose fold (of `folds`) differs.
pub fn supervised(runs: &[Run], init: &Path, out: &Path, o: &Opts, stage: &str, holdout: Option<(u64, u64)>) -> Result<()> {
    let dev = device();
    // Training always starts a new head (the tower stage saves an untrained one).
    let m = build((init != Path::new("none")).then_some(init), false, &dev)?;
    let head_stage = stage == "head";
    let vars = if head_stage { m.head_vars.all_vars() } else { m.tower_vars.all_vars() };
    let mut opt = AdamW::new(vars, ParamsAdamW { lr: o.lr, weight_decay: 0.01, ..Default::default() })?;
    let use_run = |ri: usize| holdout.is_none_or(|(k, f)| fold_of(&runs[ri].s.path, f) != k);
    // Validation: pairs of the training runs with a pair hash in the lowest 5 %.
    let all = bags(runs, &use_run);
    let is_val = |run: usize, rows: &[u32]| -> bool {
        let pair = runs[run].s.wid[rows[0] as usize][1];
        ((pair as u64 ^ ((run as u64) << 40)).wrapping_mul(0x9e3779b97f4a7c15) >> 40) % 100 < 5
    };
    let split = |val: bool| Bags {
        pos: all.pos.iter().filter(|p| is_val(p.0, &p.1) == val).cloned().collect(),
        dec: all.dec.clone(),
        hard: all.hard.clone(),
    };
    let (tr, va) = (split(false), split(true));
    anyhow::ensure!(!tr.pos.is_empty() && !va.pos.is_empty() && !all.dec.is_empty(), "{stage}: no positive or decoy bags");
    eprintln!(
        "{stage}: runs {} positive bags train {} val {} decoy bags {} hard {}",
        (0..runs.len()).filter(|&r| use_run(r)).count(),
        tr.pos.len(),
        va.pos.len(),
        all.dec.len(),
        all.hard.len()
    );
    std::fs::create_dir_all(out)?;
    let mut log = std::fs::File::create(out.join(format!("{stage}.tsv")))?;
    writeln!(log, "step\tloss\tval\tlr\twindows_per_s")?;
    let np = o.batch / 24;
    let (nh, nr) = (np, np);
    let t0 = Instant::now();
    let mut best = f64::INFINITY;
    let mut windows = 0usize;
    let loss_of = |b: &Batch| -> Result<Tensor> {
        let x = inputs(&b.enc, &dev)?;
        let t = m.tower.forward(&x)?;
        if head_stage {
            let hd = m.head.forward(&t, &x)?;
            Ok((objective(b, &hd.fused, &dev)? + (objective(b, &hd.lib, &dev)? * 0.5)?)?)
        } else {
            objective(b, &t.logit, &dev)
        }
    };
    let mut vrng = ChaCha8Rng::seed_from_u64(o.seed + 99);
    let val_batches: Vec<Batch> = (0..20).map(|_| batch(runs, &va, np, nh, nr, head_stage, &mut vrng)).collect();
    std::thread::scope(|scope| -> Result<()> {
        let (tx, rx) = sync_channel::<Batch>(2 * o.workers);
        for wkr in 0..o.workers {
            let tx = tx.clone();
            let tr = &tr;
            scope.spawn(move || {
                let mut rng = ChaCha8Rng::seed_from_u64(o.seed * 1000 + 7 + wkr as u64);
                while tx.send(batch(runs, tr, np, nh, nr, head_stage, &mut rng)).is_ok() {}
            });
        }
        drop(tx);
        let (mut acc, mut since) = (0.0f64, 0usize);
        for step in 0..o.steps {
            let b = rx.recv()?;
            windows += b.label.len();
            let loss = loss_of(&b)?;
            opt.set_learning_rate(lr_at(o, step));
            opt.backward_step(&loss)?;
            acc += f64::from(loss.to_scalar::<f32>()?);
            since += 1;
            if (step + 1) % o.eval_every == 0 || step + 1 == o.steps {
                let mut v = 0.0;
                for b in &val_batches {
                    v += f64::from(loss_of(b)?.to_scalar::<f32>()?);
                }
                v /= val_batches.len() as f64;
                let rate = windows as f64 / t0.elapsed().as_secs_f64();
                writeln!(log, "{}\t{:.5}\t{v:.5}\t{:.2e}\t{rate:.0}", step + 1, acc / since as f64, lr_at(o, step))?;
                log.flush()?;
                eprintln!("{stage} step {} loss {:.4} val {v:.4} {rate:.0} win/s", step + 1, acc / since as f64);
                (acc, since) = (0.0, 0);
                save(&out.join("last"), &m)?;
                if v < best {
                    best = v;
                    save(&out.join("best"), &m)?;
                }
            }
        }
        drop(rx);
        Ok(())
    })
}

/// Per row of each stem `[signal, library, fused, embedding (EMB)]` as f32 to `<out>/<stem name>.pred.f32`.
/// `holdout`: only stems of fold K (of F).
/// `lib_noise` > 0: gate X library perturbation (see `Enc::perturb_lib`), seeded per chunk.
pub fn predict(runs: &[Run], ckpt: &Path, out: &Path, batch: usize, holdout: Option<(u64, u64)>, lib_noise: f32) -> Result<()> {
    let dev = device();
    let m = build(Some(ckpt), true, &dev)?;
    std::fs::create_dir_all(out)?;
    for r in runs {
        if holdout.is_some_and(|(k, f)| fold_of(&r.s.path, f) != k) {
            continue;
        }
        let t0 = Instant::now();
        let n = r.s.n;
        let one = std::slice::from_ref(r);
        let chunks: Vec<std::ops::Range<usize>> = (0..n).step_by(batch).map(|s| s..(s + batch).min(n)).collect();
        let mut res = vec![0.0f32; n * PRED];
        let nw = 12usize;
        let (mut kept, mut pairs) = (0usize, 0usize);
        std::thread::scope(|scope| -> Result<()> {
            let mut rxs = Vec::new();
            for wkr in 0..nw {
                let (tx, rx) = sync_channel::<(Enc, usize, usize)>(2);
                rxs.push(rx);
                let chunks = &chunks;
                scope.spawn(move || {
                    for c in (wkr..chunks.len()).step_by(nw) {
                        let mut rng = ChaCha8Rng::seed_from_u64(c as u64);
                        let rows: Vec<_> = chunks[c].clone().map(|x| (0, x, x)).collect();
                        let mut e = Enc::build(one, &rows, false, &mut rng);
                        let (k, p) = if lib_noise > 0.0 { e.perturb_lib(lib_noise, &mut rng) } else { (0, 0) };
                        if tx.send((e, k, p)).is_err() {
                            break;
                        }
                    }
                });
            }
            for (c, range) in chunks.iter().enumerate() {
                let (e, k, p) = rxs[c % nw].recv()?;
                kept += k;
                pairs += p;
                let x = inputs(&e, &dev)?;
                let t = m.tower.forward(&x)?;
                let hd = m.head.forward(&t, &x)?;
                let cols = Tensor::cat(&[&t.logit.unsqueeze(1)?, &hd.lib.unsqueeze(1)?, &hd.fused.unsqueeze(1)?, &hd.emb], 1)?;
                let v = cols.flatten_all()?.to_vec1::<f32>()?;
                res[range.start * PRED..range.end * PRED].copy_from_slice(&v);
            }
            Ok(())
        })?;
        let name = r.s.path.file_name().unwrap().to_string_lossy().to_string();
        let bytes: Vec<u8> = res.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(out.join(format!("{name}.pred.f32")), bytes)?;
        eprintln!("predict {name}: {n} rows in {:.1} s", t0.elapsed().as_secs_f64());
        if lib_noise > 0.0 {
            eprintln!("gate X {name}: library pair order kept {:.3}", kept as f64 / pairs.max(1) as f64);
        }
    }
    Ok(())
}
