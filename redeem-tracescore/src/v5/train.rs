//! v5 training: self-supervised pretraining, supervised fine-tuning with context, and prediction.

use anyhow::{Context, Result};
use candle_core::{DType, Device, Tensor};
use candle_nn::{AdamW, Optimizer, ParamsAdamW, VarBuilder, VarMap};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::io::Write;
use std::path::Path;
use std::sync::mpsc::sync_channel;
use std::time::Instant;

use super::data::{Ctx, Enc, Ssl, Stem};
use super::model::{Cfg, Model};
use super::{CH, EDGE, EMB, K, KN, SCAL, T, TIM, TMETA, TOK};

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

struct EncT {
    tok: Tensor,
    meta: Tensor,
    im: Tensor,
    scal: Tensor,
    bias: Tensor,
}

fn enc_tensors(e: &Enc, dev: &Device) -> Result<EncT> {
    let w = e.w;
    Ok(EncT {
        tok: Tensor::from_slice(&e.tok, (w, TOK, CH, T), dev)?,
        meta: Tensor::from_slice(&e.meta, (w, TOK, TMETA), dev)?,
        im: Tensor::from_slice(&e.im, (w, TOK, TIM), dev)?,
        scal: Tensor::from_slice(&e.scal, (w, SCAL), dev)?,
        bias: Tensor::from_slice(&e.bias, (w, TOK + 1), dev)?,
    })
}

fn bce(logit: &Tensor, y: &Tensor) -> candle_core::Result<Tensor> {
    let sp = (logit.abs()?.neg()?.exp()? + 1.0)?.log()?;
    ((logit.relu()? - (logit * y)?)? + sp)?.mean_all()
}

pub fn save(dir: &Path, varmap: &VarMap, cfg: &Cfg) -> Result<()> {
    std::fs::create_dir_all(dir)?;
    varmap.save(dir.join("model.safetensors"))?;
    std::fs::write(dir.join("model.json"), serde_json::to_vec_pretty(cfg)?)?;
    Ok(())
}

/// A new model, or one loaded from `init` (all tensors of the checkpoint; new tensors keep their initialisation).
pub fn build(init: Option<&Path>, dev: &Device) -> Result<(Model, VarMap)> {
    let cfg: Cfg = match init {
        Some(d) => serde_json::from_slice(&std::fs::read(d.join("model.json")).context("model.json")?)?,
        None => Cfg::default(),
    };
    let mut varmap = VarMap::new();
    let model = Model::new(cfg, VarBuilder::from_varmap(&varmap, DType::F32, dev))?;
    if let Some(d) = init {
        varmap.load(d.join("model.safetensors"))?;
    }
    Ok((model, varmap))
}

fn device() -> Device {
    Device::cuda_if_available(0).unwrap_or(Device::Cpu)
}

/// Rows sampled uniformly over all windows of all stems.
fn sample_rows(stems: &[Stem], n: usize, rng: &mut impl Rng) -> Vec<(usize, usize)> {
    let total: usize = stems.iter().map(|s| s.n).sum();
    (0..n)
        .map(|_| {
            let mut x = rng.gen_range(0..total);
            for (i, s) in stems.iter().enumerate() {
                if x < s.n {
                    return (i, x);
                }
                x -= s.n;
            }
            unreachable!()
        })
        .collect()
}

pub fn pretrain(stems: &[Stem], out: &Path, o: &Opts) -> Result<()> {
    let dev = device();
    let (model, varmap) = build(None, &dev)?;
    let mut opt = AdamW::new(varmap.all_vars(), ParamsAdamW { lr: o.lr, weight_decay: 0.01, ..Default::default() })?;
    std::fs::create_dir_all(out)?;
    let mut log = std::fs::File::create(out.join("pretrain.tsv"))?;
    writeln!(log, "step\tloss\trecon\tswap\tlib\tlr\twindows_per_s")?;
    let ssl = Ssl { mask: 0.15, swap: 0.3, hide_lib: 0.5 };
    let t0 = Instant::now();
    std::thread::scope(|scope| -> Result<()> {
        let (tx, rx) = sync_channel::<Enc>(2 * o.workers);
        for wkr in 0..o.workers {
            let tx = tx.clone();
            scope.spawn(move || {
                let mut rng = ChaCha8Rng::seed_from_u64(o.seed * 1000 + wkr as u64);
                loop {
                    let rows = sample_rows(stems, o.batch, &mut rng);
                    if tx.send(Enc::build(stems, &rows, Some(ssl), &mut rng)).is_err() {
                        break;
                    }
                }
            });
        }
        drop(tx);
        let mut acc = [0.0f64; 4];
        for step in 0..o.steps {
            let e = rx.recv()?;
            let x = enc_tensors(&e, &dev)?;
            let w = e.w;
            let out_ = model.encode(&x.tok, &x.meta, &x.im, &x.scal, &x.bias)?;
            let present = x.meta.narrow(2, 3, 1)?.squeeze(2)?.narrow(1, 0, K)?.contiguous()?;
            let (r, s, l) = model.ssl_losses(
                &out_,
                &Tensor::from_slice(&e.recon, (w, K, T), &dev)?,
                &Tensor::from_slice(&e.recon_mask, (w, K, T), &dev)?,
                &Tensor::from_slice(&e.swapped, (w, K), &dev)?,
                &present,
                &Tensor::from_slice(&e.lib, (w, K), &dev)?,
                &Tensor::from_slice(&e.lib_hidden, w, &dev)?,
            )?;
            let loss = (((&r * 20.0)? + &s)? + &l)?;
            opt.set_learning_rate(lr_at(o, step));
            opt.backward_step(&loss)?;
            for (a, v) in acc.iter_mut().zip([&loss, &r, &s, &l]) {
                *a += f64::from(v.to_scalar::<f32>()?);
            }
            if (step + 1) % 100 == 0 {
                let n = 100.0;
                let rate = ((step + 1) * o.batch) as f64 / t0.elapsed().as_secs_f64();
                writeln!(log, "{}\t{:.5}\t{:.5}\t{:.5}\t{:.5}\t{:.2e}\t{rate:.0}", step + 1, acc[0] / n, acc[1] / n, acc[2] / n, acc[3] / n, lr_at(o, step))?;
                log.flush()?;
                eprintln!("pretrain step {} loss {:.4} recon {:.5} swap {:.4} lib {:.4} {rate:.0} win/s", step + 1, acc[0] / n, acc[1] / n, acc[2] / n, acc[3] / n);
                acc = [0.0; 4];
            }
            if (step + 1) % 5000 == 0 || step + 1 == o.steps {
                save(out, &varmap, &model.cfg)?;
            }
        }
        // Stop the workers: dropping the receiver makes their next send fail.
        drop(rx);
        Ok(())
    })
}

/// Anchor rows of a fine-tuning set: labelled (0/1) core rows, split into training and validation by pair hash.
struct Anchors {
    pos: Vec<(usize, usize)>,
    neg: Vec<(usize, usize)>,
    val: Vec<(usize, usize)>,
}

fn anchors(stems: &[Stem], val_pct: u64) -> Anchors {
    let mut a = Anchors { pos: Vec::new(), neg: Vec::new(), val: Vec::new() };
    for (si, s) in stems.iter().enumerate() {
        for r in 0..s.n {
            let [_, pair, _, context] = s.wid[r];
            if context != 0 || s.label[r] < 0 {
                continue;
            }
            let hsh = (pair as u64 ^ ((si as u64) << 40)).wrapping_mul(0x9e3779b97f4a7c15) >> 40;
            if hsh % 100 < val_pct {
                a.val.push((si, r));
            } else if s.label[r] == 1 {
                a.pos.push((si, r));
            } else {
                a.neg.push((si, r));
            }
        }
    }
    a
}

/// Loss of one context batch: context BCE + 0.5 encoder-only BCE of the anchors.
fn ctx_loss(model: &Model, c: &Ctx, dev: &Device) -> Result<(Tensor, Tensor, Tensor)> {
    let x = enc_tensors(&c.enc, dev)?;
    let o = model.encode(&x.tok, &x.meta, &x.im, &x.scal, &x.bias)?;
    let (hs, hn) = model.split(&o.h, c.b)?;
    let edge = Tensor::from_slice(&c.edge, (c.b, KN, EDGE), dev)?;
    let nmask = Tensor::from_slice(&c.nmask, (c.b, KN), dev)?;
    let (logit, _) = model.context(&hs, &hn, &edge, &nmask)?;
    let logit0 = model.logit0(&hs)?;
    let y = Tensor::from_slice(&c.label, c.b, dev)?;
    let l1 = bce(&logit, &y)?;
    let l0 = bce(&logit0, &y)?;
    Ok(((&l1 + (&l0 * 0.5)?)?, l1, l0))
}

pub fn finetune(stems: &[Stem], init: Option<&Path>, out: &Path, o: &Opts) -> Result<()> {
    let dev = device();
    let (model, varmap) = build(init, &dev)?;
    let mut opt = AdamW::new(varmap.all_vars(), ParamsAdamW { lr: o.lr, weight_decay: 0.01, ..Default::default() })?;
    let a = anchors(stems, 5);
    eprintln!("finetune anchors: positives {} negatives {} validation {}", a.pos.len(), a.neg.len(), a.val.len());
    std::fs::create_dir_all(out)?;
    let mut log = std::fs::File::create(out.join("finetune.tsv"))?;
    writeln!(log, "step\tloss\tbce\tbce0\tval_bce\tval_bce0\tlr\tanchors_per_s")?;
    let mut rng = ChaCha8Rng::seed_from_u64(o.seed);
    let mut val = a.val.clone();
    for i in 0..val.len().min(40_000) {
        let j = rng.gen_range(i..val.len());
        val.swap(i, j);
    }
    val.truncate(40_000);
    let t0 = Instant::now();
    let mut best = f64::INFINITY;
    std::thread::scope(|scope| -> Result<()> {
        let (tx, rx) = sync_channel::<Ctx>(2 * o.workers);
        for wkr in 0..o.workers {
            let tx = tx.clone();
            let (pos, neg) = (&a.pos, &a.neg);
            scope.spawn(move || {
                let mut rng = ChaCha8Rng::seed_from_u64(o.seed * 1000 + 7 + wkr as u64);
                loop {
                    let rows: Vec<(usize, usize)> = (0..o.batch)
                        .map(|i| if i % 2 == 0 { pos[rng.gen_range(0..pos.len())] } else { neg[rng.gen_range(0..neg.len())] })
                        .collect();
                    if tx.send(Ctx::build(stems, &rows, &mut rng)).is_err() {
                        break;
                    }
                }
            });
        }
        drop(tx);
        let mut acc = [0.0f64; 3];
        let mut since = 0usize;
        for step in 0..o.steps {
            let c = rx.recv()?;
            let (loss, l1, l0) = ctx_loss(&model, &c, &dev)?;
            opt.set_learning_rate(lr_at(o, step));
            opt.backward_step(&loss)?;
            for (s, v) in acc.iter_mut().zip([&loss, &l1, &l0]) {
                *s += f64::from(v.to_scalar::<f32>()?);
            }
            since += 1;
            if (step + 1) % o.eval_every == 0 || step + 1 == o.steps {
                let (mut vb, mut vb0, mut nb) = (0.0, 0.0, 0.0);
                for chunk in val.chunks(o.batch) {
                    let c = Ctx::build(stems, chunk, &mut rng);
                    let (_, l1, l0) = ctx_loss(&model, &c, &dev)?;
                    vb += f64::from(l1.to_scalar::<f32>()?) * chunk.len() as f64;
                    vb0 += f64::from(l0.to_scalar::<f32>()?) * chunk.len() as f64;
                    nb += chunk.len() as f64;
                }
                let n = since as f64;
                let rate = ((step + 1) * o.batch) as f64 / t0.elapsed().as_secs_f64();
                writeln!(log, "{}\t{:.5}\t{:.5}\t{:.5}\t{:.5}\t{:.5}\t{:.2e}\t{rate:.0}", step + 1, acc[0] / n, acc[1] / n, acc[2] / n, vb / nb, vb0 / nb, lr_at(o, step))?;
                log.flush()?;
                eprintln!("finetune step {} loss {:.4} val_bce {:.4} val_bce0 {:.4} {rate:.0} anchors/s", step + 1, acc[0] / n, vb / nb, vb0 / nb);
                acc = [0.0; 3];
                since = 0;
                save(&out.join("last"), &varmap, &model.cfg)?;
                if vb / nb < best {
                    best = vb / nb;
                    save(&out.join("best"), &varmap, &model.cfg)?;
                }
            }
        }
        drop(rx);
        Ok(())
    })
}

/// Per row of each stem: `[logit, logit0, embedding (EMB)]` as f32 to `<out>/<stem name>.pred.f32`.
pub fn predict(stems: &[Stem], ckpt: &Path, out: &Path, batch: usize) -> Result<()> {
    let dev = device();
    let (model, _vm) = build(Some(ckpt), &dev)?;
    std::fs::create_dir_all(out)?;
    for s in stems {
        let t0 = Instant::now();
        let rows: Vec<(usize, usize)> = (0..s.n).map(|r| (0, r)).collect();
        let one = std::slice::from_ref(s);
        // Encoder pass over all rows (embeddings kept on the device).
        let mut hs = Vec::new();
        let mut l0 = Vec::new();
        let chunks: Vec<&[(usize, usize)]> = rows.chunks(batch).collect();
        // Host batches are built by worker threads (in chunk order through per-worker channels).
        let nw = 12usize;
        std::thread::scope(|scope| -> Result<()> {
            let mut rxs = Vec::new();
            for wkr in 0..nw {
                let (tx, rx) = sync_channel::<Enc>(2);
                rxs.push(rx);
                let chunks = &chunks;
                scope.spawn(move || {
                    let mut rng = ChaCha8Rng::seed_from_u64(wkr as u64);
                    for c in (wkr..chunks.len()).step_by(nw) {
                        if tx.send(Enc::build(one, chunks[c], None, &mut rng)).is_err() {
                            break;
                        }
                    }
                });
            }
            for c in 0..chunks.len() {
                let e = rxs[c % nw].recv()?;
                let x = enc_tensors(&e, &dev)?;
                let o = model.encode(&x.tok, &x.meta, &x.im, &x.scal, &x.bias).with_context(|| format!("chunk {c} of {} ({} rows)", chunks.len(), e.w))?;
                l0.extend(model.logit0(&o.h)?.to_vec1::<f32>()?);
                hs.extend(o.h.flatten_all()?.to_vec1::<f32>()?);
                if c % 200 == 0 {
                    eprintln!("predict chunk {c}/{} {:.1} s", chunks.len(), t0.elapsed().as_secs_f64());
                }
            }
            Ok(())
        })?;
        // Window embeddings stay on the host: long-lived device buffers between the batch buffers made the device
        // memory pool grow until out of memory.
        let d = model.cfg.d;
        let h = hs;
        let mut out_rows = vec![0.0f32; s.n * (2 + EMB)];
        for start in (0..s.n).step_by(batch) {
            let end = (start + batch).min(s.n);
            let b = end - start;
            let mut hn = Vec::with_capacity(b * KN * d);
            let mut nmask = vec![0.0f32; b * KN];
            let mut edge = vec![0.0f32; b * KN * EDGE];
            for (i, r) in (start..end).enumerate() {
                for (k, &j) in s.neighbours(r).iter().enumerate() {
                    let src = if j >= 0 { j as usize } else { r };
                    hn.extend_from_slice(&h[src * d..(src + 1) * d]);
                    if j >= 0 {
                        nmask[i * KN + k] = 1.0;
                        for e in 0..EDGE {
                            edge[(i * KN + k) * EDGE + e] = s.edge(r, k, e);
                        }
                    }
                }
            }
            let hsel = Tensor::from_slice(&h[start * d..end * d], (b, d), &dev)?;
            let hn = Tensor::from_vec(hn, (b, KN, d), &dev)?;
            let (logit, emb) = model.context(
                &hsel,
                &hn,
                &Tensor::from_vec(edge, (b, KN, EDGE), &dev)?,
                &Tensor::from_vec(nmask, (b, KN), &dev)?,
            )?;
            let logit = logit.to_vec1::<f32>()?;
            let emb = emb.to_vec2::<f32>()?;
            for i in 0..b {
                let o = (start + i) * (2 + EMB);
                out_rows[o] = logit[i];
                out_rows[o + 1] = l0[start + i];
                out_rows[o + 2..o + 2 + EMB].copy_from_slice(&emb[i]);
            }
        }
        let name = s.path.file_name().unwrap().to_string_lossy().to_string();
        let bytes: Vec<u8> = out_rows.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(out.join(format!("{name}.pred.f32")), bytes)?;
        eprintln!("predict {name}: {} rows in {:.1} s", s.n, t0.elapsed().as_secs_f64());
    }
    Ok(())
}
