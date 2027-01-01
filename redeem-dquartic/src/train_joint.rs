//! Training loop for the joint candidate model ([`crate::joint`]): narrow-to-wide blocks built
//! per batch on a background thread, AdamW, validation on held-out anchor peptides.

use std::fs::OpenOptions;
use std::io::Write;
use std::path::PathBuf;
use std::sync::{mpsc, Arc};
use std::time::Instant;

use anyhow::Result;
use candle_core::{DType, Device};
use candle_nn::{AdamW, Optimizer, ParamsAdamW, VarBuilder, VarMap};
use rand::{rngs::StdRng, seq::SliceRandom, Rng, SeedableRng};
use rayon::prelude::*;

use crate::extract::Run;
use crate::joint::{
    assign_hints, collate_joint, evaluate_joint, evaluate_joint_oracle, evaluate_joint_teacher, joint_pair, JointBatch, JointConfig, JointMetrics, JointModel, JointParams,
    JointSample, NarrowMode,
};
use crate::joint_mix::{donors_for, mixed_joint_pair};
use crate::joint_wide::joint_wide;
use crate::library::{self, Library};
use crate::window::{Params, Query};

#[derive(clap::Args, Debug, serde::Serialize)]
pub struct TrainJointArgs {
    /// Run stores of narrow-window DIA runs (comma-separated).
    #[arg(long, value_delimiter = ',', required = true)]
    pub store: Vec<PathBuf>,
    /// TSVs with columns precursor_id, mz, charge, rt (seconds): one per store, or one for all.
    #[arg(long, value_delimiter = ',', required = true)]
    pub queries: Vec<PathBuf>,
    #[arg(long)]
    pub out: PathBuf,
    /// Narrow windows merged per block; each sample draws one of these.
    #[arg(long, value_delimiter = ',', default_value = "4,8,12")]
    pub merge: Vec<usize>,
    #[arg(long, default_value_t = 32)]
    pub scans: usize,
    #[arg(long, default_value_t = 10.0)]
    pub ppm: f64,
    #[arg(long, default_value_t = 3)]
    pub min_points: usize,
    #[arg(long, default_value_t = 16)]
    pub batch: usize,
    #[arg(long, default_value_t = 2048)]
    pub max_tracks: usize,
    #[arg(long, default_value_t = 512)]
    pub max_ms1: usize,
    /// Candidates per block (anchor + present identifications + absent ones). Astral 2 Th
    /// blocks of 4-8 windows hold more than 24 identifications within 32 cycles.
    #[arg(long, default_value_t = 64)]
    pub max_candidates: usize,
    /// Absent candidates per block (identifications of the block eluting > 120 s away).
    #[arg(long, default_value_t = 4)]
    pub negatives: usize,
    #[arg(long, default_value_t = 0.5)]
    pub presence_weight: f64,
    /// Weight of the share loss on unassigned intensity (background without a candidate). Below 1
    /// it penalises over-suppression less: D empties 10% of spectra on hard precursors.
    #[arg(long, default_value_t = 1.0)]
    pub unassigned_weight: f64,
    #[arg(long, default_value_t = 10)]
    pub epochs: usize,
    #[arg(long, default_value_t = 1e-3)]
    pub lr: f64,
    #[arg(long, default_value_t = 500)]
    pub warmup: usize,
    #[arg(long, default_value_t = 128)]
    pub dim: usize,
    #[arg(long, default_value_t = 4)]
    pub layers: usize,
    #[arg(long, default_value_t = 4)]
    pub heads: usize,
    #[arg(long, default_value_t = 16)]
    pub rank: usize,
    #[arg(long, default_value_t = 0.1)]
    pub val_frac: f64,
    #[arg(long, default_value_t = 1024)]
    pub val_max: usize,
    #[arg(long, default_value_t = 0)]
    pub seed: u64,
    #[arg(long)]
    pub init: Option<PathBuf>,
    /// "cpu" or a CUDA ordinal ("0").
    #[arg(long, default_value = "0")]
    pub device: String,
    #[arg(long, default_value_t = 100)]
    pub log_every: usize,
    /// Stop after this many optimiser steps (0: no limit).
    #[arg(long, default_value_t = 0)]
    pub max_steps: usize,
    /// Skip stores whose median MS2 window is wider than this (Th): narrow-to-wide labels need
    /// narrow windows. 0: keep all.
    #[arg(long, default_value_t = 4.0)]
    pub max_window: f64,
    /// Predicted fragment libraries (`dquartic library`, comma-separated) used as optional
    /// candidate hints. Without them the model is trained for discovery only.
    #[arg(long, value_delimiter = ',')]
    pub library: Vec<PathBuf>,
    /// Probability that a candidate gets no hint (so one model serves both modes).
    #[arg(long, default_value_t = 0.5)]
    pub hint_dropout: f64,
    /// Probability that a candidate gets a random other precursor's fragments as its hint.
    #[arg(long, default_value_t = 0.2)]
    pub decoy_hint: f64,
    /// Option B assignment-space refinement steps recorded in the checkpoint config.
    #[arg(long, default_value_t = 0)]
    pub refinement_steps: usize,
    /// Assignment-space Gaussian noise scale for epsilon training and sampling (0: no-noise control).
    #[arg(long, default_value_t = 0.0)]
    pub refinement_noise: f32,
    /// Train the assignment-space interference diffusion model.
    #[arg(long, default_value_t = false)]
    pub diffusion: bool,
    /// Probability of constructing a mixed interference sample.
    #[arg(long, default_value_t = 0.5)]
    pub mix_prob: f64,
    /// Maximum number of extra donor windows per sample.
    #[arg(long, default_value_t = 2)]
    pub max_donors: usize,
    /// Inclusive donor intensity scale range, for example `0.1,1.0`.
    #[arg(long, value_delimiter = ',', default_value = "0.3,1.5")]
    pub donor_scale: Vec<f32>,
    /// Number of assignment refinement steps used for validation and sampling.
    #[arg(long, default_value_t = 8)]
    pub sample_steps: usize,
    /// Gaussian assignment noise used during sampling.
    #[arg(long, default_value_t = 0.0)]
    pub noise: f32,
    /// After training (or right away with `--epochs 0 --init <ckpt>`), evaluate the best model's
    /// per-window cosine on the first `--sweep-batches` validation batches at each of these step
    /// counts, e.g. `1,8,32,128,512,1000`. Written to sweep.tsv one row at a time.
    #[arg(long, value_delimiter = ',')]
    pub sweep_steps: Vec<usize>,
    #[arg(long, default_value_t = 20)]
    pub sweep_batches: usize,
    /// Fraction of diffusion training examples whose corrupted state starts from the model's own
    /// detached one-step prediction (teaches correction instead of copying at small t).
    #[arg(long, default_value_t = 0.0)]
    pub self_cond: f32,
    /// Recycling (DESIGN "Rethink", option A): up to this many extra passes on the model's own
    /// predictions (0: off). Validation and `--sweep-steps` then count recycled passes (0 = the
    /// one-shot pass). Not combinable with `--diffusion`.
    #[arg(long, default_value_t = 0)]
    pub recycle: usize,
    /// Option B: maximum logit-space noise on the recycled prediction (0: deterministic A).
    #[arg(long, default_value_t = 0.0)]
    pub recycle_noise: f32,
    /// Diagnostic D1 (diffusion models): evaluate with the label-derived state at these t, e.g.
    /// `0.1,0.25,0.5,1`, on the `--sweep-batches` subset. Written to teacher.tsv.
    #[arg(long, value_delimiter = ',')]
    pub sweep_teacher: Vec<f32>,
    /// Diagnostic G2 (docs/directions): on the `--sweep-batches` subset, evaluate normally and
    /// with oracle presence (only truly present candidates visible). Written to oracle.tsv.
    #[arg(long)]
    pub sweep_oracle: bool,
    /// Design 2 (DESIGN "Diffusion v2"): Gaussian diffusion over per-source intensity stacks
    /// with the observation as a hard mixture constraint. `--sweep-teacher` values are then
    /// noise levels sigma. Not combinable with `--diffusion` or `--recycle`.
    #[arg(long, default_value_t = false)]
    pub source_diffusion: bool,
    #[arg(long, default_value_t = 0.05)]
    pub sigma_min: f32,
    #[arg(long, default_value_t = 20.0)]
    pub sigma_max: f32,
    /// Design 2 sampler stochasticity (0: DDIM, 1: ancestral).
    #[arg(long, default_value_t = 0.0)]
    pub eta: f32,
    /// Design 3 (DESIGN "Diffusion v3"): per-candidate source prior that never sees the window,
    /// sampled with a mixture projection onto it. Uses --sigma-min/--sigma-max/--eta. Trains from
    /// scratch (no --init needed).
    #[arg(long, default_value_t = false)]
    pub prior_diffusion: bool,
    /// Design 3 weight of the "unexplained" share in the projection.
    #[arg(long, default_value_t = 0.1)]
    pub prior_beta: f32,
    /// Design 3 hidden width and mixing layers (0 = --dim / --layers). Activations are
    /// `[batch, candidates, tracks, width]`: at the defaults (16, 64, 2048, 128) and 4 layers
    /// they exceed an 80 GB A100.
    #[arg(long, default_value_t = 0)]
    pub prior_dim: usize,
    #[arg(long, default_value_t = 0)]
    pub prior_layers: usize,
    /// Cosine threshold for peptide-pure source targets; 0 disables narrowing.
    #[arg(long, default_value_t = 0.0)]
    pub narrow_target: f32,
    /// Keep real wide-window stores and sample them with `joint_wide`.
    #[arg(long)]
    pub wide_joint: bool,
    /// Probability of drawing a wide item when both pools remain.
    #[arg(long, default_value_t = 0.5)]
    pub wide_frac: f64,
    /// Limit each epoch to this many batches (0: full shuffled order).
    #[arg(long, default_value_t = 0)]
    pub epoch_steps: usize,
    /// Narrow-target ablation: keep every co-eluting track of the candidate's window, not only
    /// its b/y-matched ones (the single-query `peptide_target` rule).
    #[arg(long)]
    pub narrow_all: bool,
    /// Narrow-target ablation: label the intensity removed by narrowing as unassigned (a
    /// background source without candidate) instead of leaving it unlabelled.
    #[arg(long)]
    pub narrow_unassigned: bool,
}

fn fnv(s: &str) -> u64 {
    s.bytes().fold(0xcbf2_9ce4_8422_2325, |h, b| (h ^ b as u64).wrapping_mul(0x100_0000_01b3))
}

#[derive(Clone)]
struct Loader {
    runs: Arc<Vec<Run>>,
    /// Per-run queries sorted by m/z; items are `(run, query)` anchors.
    queries: Arc<Vec<Vec<Query>>>,
    items: Arc<Vec<(usize, usize)>>,
    wide: Arc<Vec<bool>>,
    merges: Vec<usize>,
    params: Params,
    jp: JointParams,
    batch: usize,
    max_tracks: usize,
    max_ms1: usize,
    library: Arc<Library>,
    keys: Arc<Vec<String>>,
    hint_dropout: f64,
    decoy_hint: f64,
    mix_prob: f64,
    max_donors: usize,
    donor_scale: (f32, f32),
    narrow_target: f32,
    narrow_mode: NarrowMode,
    wide_joint: bool,
    wide_frac: f64,
}

impl Loader {
    fn batches(&self, order: Vec<usize>, seed: u64) -> mpsc::Receiver<JointBatch> {
        let (tx, rx) = mpsc::sync_channel(4);
        let l = self.clone();
        std::thread::spawn(move || {
            for chunk in order.chunks(l.batch) {
                let samples: Vec<JointSample> = chunk
                    .par_iter()
                    .filter_map(|&i| {
                        let h = (i as u64 ^ seed).wrapping_mul(0x9e37_79b9_7f4a_7c15);
                        let jp = JointParams { merge: l.merges[(h >> 32) as usize % l.merges.len()], ..l.jp.clone() };
                        let (ri, qi) = l.items[i];
                        let qs = &l.queries[ri];
                        let mut s = if l.wide_joint && l.wide[i] {
                            joint_wide(&l.runs[ri], qs, &qs[qi], &l.params, &jp, l.narrow_target, l.narrow_mode, h)?
                        } else if l.mix_prob > 0.0 && StdRng::seed_from_u64(h ^ 0xa5a5).gen::<f64>() < l.mix_prob {
                            let ds = donors_for(qs, &qs[qi], l.max_donors, l.donor_scale, h ^ 0x41c6);
                            mixed_joint_pair(&l.runs[ri], qs, &qs[qi], &l.params, &jp, &ds, h)?
                        } else {
                            joint_pair(&l.runs[ri], qs, &qs[qi], &l.params, &jp, h)?
                        };
                        if l.narrow_target > 0.0 && !(l.wide_joint && l.wide[i]) {
                            crate::joint::narrow_shares_with(&mut s, l.narrow_target, l.narrow_mode);
                        }
                        let mut rng = StdRng::seed_from_u64(h ^ 0x5bd1_e995);
                        assign_hints(&mut s.candidates, &l.library, &l.keys, l.hint_dropout, l.decoy_hint, &mut rng);
                        Some(s)
                    })
                    .collect();
                if samples.is_empty() {
                    continue;
                }
                match collate_joint(&samples, l.max_tracks, l.max_ms1, &Device::Cpu) {
                    Ok(b) => {
                        if tx.send(b).is_err() {
                            return;
                        }
                    }
                    Err(e) => return eprintln!("collate failed: {e}"),
                }
            }
        });
        rx
    }
}

fn lr_at(step: usize, warmup: usize, total: usize, lr: f64) -> f64 {
    if step < warmup {
        return lr * step as f64 / warmup as f64;
    }
    let progress = (step - warmup) as f64 / (total.saturating_sub(warmup)).max(1) as f64;
    lr * (0.1 + 0.45 * (1.0 + (std::f64::consts::PI * progress.min(1.0)).cos()))
}

pub fn train_joint(a: &TrainJointArgs) -> Result<()> {
    let dev = if a.device == "cpu" { Device::Cpu } else { Device::new_cuda(a.device.parse()?)? };
    std::fs::create_dir_all(&a.out)?;
    let t0 = Instant::now();
    let runs: Vec<Run> = a.store.iter().map(|p| Run::load(p)).collect::<Result<_>>()?;
    let read = |p: &PathBuf| -> Result<Vec<Query>> {
        let mut q: Vec<Query> = csv::ReaderBuilder::new().delimiter(b'\t').from_path(p)?.deserialize().collect::<Result<_, _>>()?;
        q.sort_by(|a, b| a.mz.total_cmp(&b.mz));
        Ok(q)
    };
    let files: Vec<Vec<Query>> = a.queries.iter().map(read).collect::<Result<_>>()?;
    anyhow::ensure!(files.len() == 1 || files.len() == runs.len(), "--queries: one file, or one per store");
    let queries: Vec<Vec<Query>> = (0..runs.len()).map(|r| files[r.min(files.len() - 1)].clone()).collect();
    // Keep narrow stores for pair training and optionally retain wide stores for real-window training.
    let narrow = |r: &Run| {
        let mut w: Vec<f64> = r.windows.iter().map(|w| w.hi - w.lo).collect();
        w.sort_by(f64::total_cmp);
        a.max_window <= 0.0 || w.get(w.len() / 2).is_some_and(|&m| m <= a.max_window)
    };
    let mut kept_runs = Vec::new();
    let mut kept_queries = Vec::new();
    let mut wide_flags = Vec::new();
    for (r, q) in runs.into_iter().zip(queries) {
        let is_narrow = narrow(&r);
        if is_narrow || a.wide_joint {
            wide_flags.push(!is_narrow);
            kept_runs.push(r);
            kept_queries.push(q);
        }
    }
    let (runs, queries) = (kept_runs, kept_queries);
    anyhow::ensure!(!runs.is_empty(), "no usable store with --max-window {} Th", a.max_window);
    let is_val = |q: &Query| {
        let peptide = q.precursor_id.split('/').next().unwrap_or("");
        (fnv(peptide) % 10_000) as f64 / 10_000.0 < a.val_frac
    };
    let items: Vec<(usize, usize)> = queries.iter().enumerate().flat_map(|(r, q)| (0..q.len()).map(move |i| (r, i))).collect();
    let item_wide: Vec<bool> = items.iter().map(|(r, _)| wide_flags[*r]).collect();
    let (val_idx, train_idx): (Vec<usize>, Vec<usize>) = (0..items.len()).partition(|&i| !item_wide[i] && is_val(&queries[items[i].0][items[i].1]));
    eprintln!("loaded {} store(s), {} narrow / {} wide stores, {} narrow / {} wide train anchors, {} val anchors ({:.1}s)", runs.len(), wide_flags.iter().filter(|&&x| !x).count(), wide_flags.iter().filter(|&&x| x).count(), train_idx.iter().filter(|&&i| !item_wide[i]).count(), train_idx.iter().filter(|&&i| item_wide[i]).count(), val_idx.len(), t0.elapsed().as_secs_f64());

    anyhow::ensure!(!(a.diffusion && a.recycle > 0), "--diffusion and --recycle are separate methods");
    anyhow::ensure!(a.recycle_noise == 0.0 || a.recycle > 0, "--recycle-noise needs --recycle");
    anyhow::ensure!(!a.source_diffusion || (!a.diffusion && a.recycle == 0), "--source-diffusion is a separate method");
    anyhow::ensure!(!a.prior_diffusion || (!a.diffusion && a.recycle == 0 && !a.source_diffusion), "--prior-diffusion is a separate method");
    let cfg = JointConfig {
        scans: a.scans, dim: a.dim, layers: a.layers, heads: a.heads, rank: a.rank,
        refinement_steps: a.refinement_steps, refinement_noise: a.refinement_noise,
        diffusion: a.diffusion, sample_steps: a.sample_steps, noise: a.noise, self_cond: a.self_cond,
        recycle: a.recycle, recycle_noise: a.recycle_noise,
        source_diffusion: a.source_diffusion, sigma_min: a.sigma_min, sigma_max: a.sigma_max, eta: a.eta,
        prior_diffusion: a.prior_diffusion, prior_beta: a.prior_beta,
        prior_dim: a.prior_dim, prior_layers: a.prior_layers,
    };
    // Validation step counts: "1" = one-shot (1 diffusion step, or 0 recycled passes), "N" = the
    // method's default (sample_steps, or all recycles).
    let (steps_1, steps_n) = if a.recycle > 0 { (0, a.recycle) } else if a.diffusion || a.source_diffusion || a.prior_diffusion { (1, a.sample_steps) } else { (1, 1) };
    std::fs::write(a.out.join("config.json"), serde_json::to_string_pretty(&cfg)?)?;
    std::fs::write(a.out.join("train_args.json"), serde_json::to_string_pretty(a)?)?;
    let mut vm = VarMap::new();
    let model = JointModel::new(&cfg, VarBuilder::from_varmap(&vm, DType::F32, &dev))?;
    if let Some(init) = &a.init {
        // Warm start: load every variable the checkpoint has. Diffusion- and recycle-only variables
        // absent from a plain checkpoint keep their (zero) initialisation, so the model starts as
        // the plain one.
        let file = unsafe { candle_core::safetensors::MmapedSafetensors::new(init)? };
        let mut missing = Vec::new();
        for (name, var) in vm.data().lock().unwrap().iter() {
            match file.load(name, var.device()) {
                Ok(t) => var.set(&t)?,
                Err(_) if name.starts_with("diffusion_") || name.starts_with("recycle.") || name.starts_with("source.") || name.starts_with("prior.") => missing.push(name.clone()),
                Err(e) => return Err(e.into()),
            }
        }
        missing.sort();
        eprintln!("init {}: {} diffusion/recycle variable(s) not in checkpoint, left at init: {:?}", init.display(), missing.len(), missing);
    }
    let n_params: usize = vm.all_vars().iter().map(|v| v.elem_count()).sum();
    let mut opt = AdamW::new(vm.all_vars(), ParamsAdamW { lr: a.lr, weight_decay: 0.01, ..Default::default() })?;
    let mut lib = Library::default();
    for p in &a.library {
        lib.extend(library::load(p)?);
    }
    let mut keys: Vec<String> = lib.keys().cloned().collect();
    keys.sort_unstable();
    let loader = Loader {
        runs: Arc::new(runs),
        queries: Arc::new(queries),
        items: Arc::new(items),
        wide: Arc::new(item_wide.clone()),
        merges: a.merge.clone(),
        params: Params { scans: a.scans, ppm: a.ppm, min_points: a.min_points },
        jp: JointParams { merge: a.merge[0], max_candidates: a.max_candidates, negatives: a.negatives },
        batch: a.batch,
        max_tracks: a.max_tracks,
        max_ms1: a.max_ms1,
        library: Arc::new(lib),
        keys: Arc::new(keys),
        hint_dropout: a.hint_dropout,
        decoy_hint: a.decoy_hint,
        mix_prob: a.mix_prob,
        max_donors: a.max_donors,
        donor_scale: (a.donor_scale.first().copied().unwrap_or(0.1), a.donor_scale.get(1).copied().unwrap_or_else(|| a.donor_scale.first().copied().unwrap_or(1.0))),
        narrow_target: a.narrow_target,
        narrow_mode: NarrowMode { all_tracks: a.narrow_all, unassigned: a.narrow_unassigned },
        wide_joint: a.wide_joint,
        wide_frac: a.wide_frac,
    };
    let stride = (val_idx.len() / a.val_max.max(1)).max(1);
    let val_pick: Vec<usize> = val_idx.iter().step_by(stride).take(a.val_max).copied().collect();
    // Validation without hints (discovery mode) and, with a library, with every candidate's own
    // hint (targeted mode).
    let val: Vec<JointBatch> = Loader { hint_dropout: 1.0, ..loader.clone() }.batches(val_pick.clone(), 0).iter().collect();
    let val_hint: Vec<JointBatch> = match a.library.is_empty() {
        true => Vec::new(),
        false => Loader { hint_dropout: 0.0, decoy_hint: 0.0, ..loader.clone() }.batches(val_pick, 0).iter().collect(),
    };
    eprintln!("{n_params} parameters, {} val batches, device {dev:?}", val.len());
    let (nc, np, un) = crate::joint::label_stats(&val)?;
    eprintln!("val blocks: {nc:.1} candidates ({np:.1} present), {:.1}% of MS2 intensity from windows without a candidate", 100.0 * un);

    let mut log = OpenOptions::new().create(true).append(true).open(a.out.join("metrics.tsv"))?;
    let mut steps_log = OpenOptions::new().create(true).append(true).open(a.out.join("steps.tsv"))?;
    if steps_log.metadata()?.len() == 0 {
        writeln!(steps_log, "epoch\tstep\tloss\tlr\tsteps_per_s\tdata_wait")?;
    }
    writeln!(log, "epoch\tstep\ttrain_loss\tval_loss\tcosine\tcosine_raw\tfrac_present\tfrac_absent\tpresence_present\tpresence_absent\tn_unique\tseconds\tcosine_src\tcosine_src_raw\tn_src\tcosine_src_1\tcosine_src_N")?;
    let report = |log: &mut std::fs::File, epoch: usize, step: usize, train: f64, m: &JointMetrics, m1: &JointMetrics, mn: &JointMetrics, secs: f64| -> Result<()> {
        eprintln!(
            "epoch {epoch}: val loss {:.4}, cosine {:.3} (raw {:.3}, {} unique), per window {:.3} (raw {:.3}, {}), intensity fraction present {:.3} / absent {:.3}, presence {:.3} / {:.3} [{secs:.0}s]",
            m.loss, m.cosine, m.cosine_raw, m.n_unique, m.cosine_src, m.cosine_src_raw, m.n_src, m.frac_present, m.frac_absent, m.presence_present, m.presence_absent
        );
        writeln!(
            log,
            "{epoch}\t{step}\t{train:.5}\t{:.5}\t{:.5}\t{:.5}\t{:.5}\t{:.5}\t{:.5}\t{:.5}\t{}\t{secs:.1}\t{:.5}\t{:.5}\t{}\t{:.5}\t{:.5}",
            m.loss, m.cosine, m.cosine_raw, m.frac_present, m.frac_absent, m.presence_present, m.presence_absent, m.n_unique, m.cosine_src, m.cosine_src_raw, m.n_src, m1.cosine_src, mn.cosine_src
        )?;
        Ok(())
    };
    let m0_1 = evaluate_joint(&model, &val, &dev, a.presence_weight, steps_1)?;
    let m0_n = evaluate_joint(&model, &val, &dev, a.presence_weight, steps_n)?;
    report(&mut log, 0, 0, f64::NAN, &m0_n, &m0_1, &m0_n, 0.0)?;
    let targeted = |epoch: usize| -> Result<()> {
        if val_hint.is_empty() {
            return Ok(());
        }
        let m = evaluate_joint(&model, &val_hint, &dev, a.presence_weight, steps_n)?;
        eprintln!(
            "epoch {epoch} with hints: per window {:.3} (raw {:.3}), presence {:.3} / {:.3}, intensity fraction absent {:.3}",
            m.cosine_src, m.cosine_src_raw, m.presence_present, m.presence_absent, m.frac_absent
        );
        Ok(())
    };
    targeted(0)?;

    let batches_per_epoch = a.epoch_steps.max(1).min(train_idx.len().div_ceil(a.batch));
    let mut total = a.epochs * if a.epoch_steps == 0 { train_idx.len().div_ceil(a.batch) } else { batches_per_epoch };
    if a.max_steps > 0 {
        total = total.min(a.max_steps);
    }
    let (mut step, mut best) = (0, f64::NEG_INFINITY);
    let mut rng = StdRng::seed_from_u64(a.seed);
    let t = Instant::now();
    for epoch in 1..=a.epochs {
        if step >= total {
            break;
        }
        let mut order = train_idx.clone();
        order.shuffle(&mut rng);
        if a.wide_joint {
            let mut narrow_order: Vec<usize> = order.iter().copied().filter(|&i| !item_wide[i]).collect();
            let mut wide_order: Vec<usize> = order.iter().copied().filter(|&i| item_wide[i]).collect();
            let mut mixed = Vec::with_capacity(order.len());
            while !narrow_order.is_empty() || !wide_order.is_empty() {
                let take_wide = if narrow_order.is_empty() { true } else if wide_order.is_empty() { false } else { rng.gen::<f64>() < a.wide_frac.clamp(0.0, 1.0) };
                if take_wide { mixed.push(wide_order.pop().unwrap()); } else { mixed.push(narrow_order.pop().unwrap()); }
            }
            order = mixed;
            if a.epoch_steps > 0 {
                order.truncate(a.epoch_steps * a.batch);
            }
        } else if a.epoch_steps > 0 {
            order.truncate(a.epoch_steps * a.batch);
        }
        let (mut acc, mut k, mut epoch_loss, mut epoch_k) = (0.0, 0, 0.0, 0);
        let (mut tick, mut waited) = (Instant::now(), 0.0);
        let rx = loader.batches(order, epoch as u64);
        loop {
            let w = Instant::now();
            let Ok(b) = rx.recv() else { break };
            waited += w.elapsed().as_secs_f64();
            step += 1;
            opt.set_learning_rate(lr_at(step, a.warmup, total, a.lr));
            let mut b = b.to_device(&dev)?;
            b.un_weight = a.unassigned_weight;
            let l = model.train_loss(&b, a.presence_weight)?;
            opt.backward_step(&l)?;
            let l = l.to_scalar::<f32>()? as f64;
            (acc, k, epoch_loss, epoch_k) = (acc + l, k + 1, epoch_loss + l, epoch_k + 1);
            if step >= total {
                break;
            }
            if step % a.log_every == 0 {
                let secs = tick.elapsed().as_secs_f64().max(1e-9);
                eprintln!(
                    "epoch {epoch} step {step}/{total}: loss {:.4}, {:.2} steps/s, {:.0}% waiting for data",
                    acc / k as f64,
                    k as f64 / secs,
                    100.0 * waited / secs
                );
                writeln!(steps_log, "{epoch}\t{step}\t{:.5}\t{:.8}\t{:.5}\t{:.5}",
                    acc / k as f64, lr_at(step, a.warmup, total, a.lr),
                    k as f64 / secs, waited / secs)?;
                (acc, k, tick, waited) = (0.0, 0, Instant::now(), 0.0);
            }
        }
        let m1 = evaluate_joint(&model, &val, &dev, a.presence_weight, steps_1)?;
        let mn = evaluate_joint(&model, &val, &dev, a.presence_weight, steps_n)?;
        report(&mut log, epoch, step, epoch_loss / epoch_k.max(1) as f64, &mn, &m1, &mn, t.elapsed().as_secs_f64())?;
        if let Some(d) = model.source_diag()? {
            eprintln!("epoch {epoch} source diffusion: {d}, share MAE 1 step {:.4} / N {:.4}, ambiguous {:.4} / {:.4}", m1.share_mae, mn.share_mae, m1.share_mae_amb, mn.share_mae_amb);
        }
        targeted(epoch)?;
        vm.save(a.out.join("last.safetensors"))?;
        // Best = highest per-window cosine (every labelled source counts).
        if mn.cosine_src > best {
            best = mn.cosine_src;
            vm.save(a.out.join("best.safetensors"))?;
        }
    }
    if !a.sweep_steps.is_empty() || !a.sweep_teacher.is_empty() || a.sweep_oracle {
        let best_path = a.out.join("best.safetensors");
        if best_path.exists() {
            vm.load(&best_path)?;
        }
        let sub = &val[..a.sweep_batches.min(val.len())];
        if !a.sweep_teacher.is_empty() {
            anyhow::ensure!(a.diffusion || a.source_diffusion || a.prior_diffusion, "--sweep-teacher needs a diffusion model");
            let mut tw = OpenOptions::new().create(true).append(true).open(a.out.join("teacher.tsv"))?;
            writeln!(tw, "t\tcosine_src\tcosine_src_raw\tn_src")?;
            for &t in &a.sweep_teacher {
                let m = evaluate_joint_teacher(&model, sub, &dev, a.presence_weight, t)?;
                eprintln!("teacher t {t}: per window {:.4} (raw {:.4}, {})", m.cosine_src, m.cosine_src_raw, m.n_src);
                writeln!(tw, "{t}\t{:.5}\t{:.5}\t{}", m.cosine_src, m.cosine_src_raw, m.n_src)?;
                tw.flush()?;
            }
        }
        if a.sweep_oracle {
            let steps = steps_n;
            let mut ow = OpenOptions::new().create(true).append(true).open(a.out.join("oracle.tsv"))?;
            writeln!(ow, "candidates\tcosine_src\tcosine_src_raw\tn_src")?;
            for (name, oracle) in [("all", false), ("present_only", true)] {
                let m = if oracle { evaluate_joint_oracle(&model, sub, &dev, a.presence_weight, steps)? } else { evaluate_joint(&model, sub, &dev, a.presence_weight, steps)? };
                eprintln!("oracle {name}: per window {:.4} (raw {:.4}, {})", m.cosine_src, m.cosine_src_raw, m.n_src);
                writeln!(ow, "{name}\t{:.5}\t{:.5}\t{}", m.cosine_src, m.cosine_src_raw, m.n_src)?;
                ow.flush()?;
            }
        }
        if a.sweep_steps.is_empty() {
            return Ok(());
        }
        let mut sw = OpenOptions::new().create(true).append(true).open(a.out.join("sweep.tsv"))?;
        writeln!(sw, "steps\tcosine_src\tcosine_src_raw\tn_src\tseconds\tshare_mae\tshare_mae_amb")?;
        for &s in &a.sweep_steps {
            let t0 = Instant::now();
            // Recycling counts passes from 0; diffusion needs at least one step.
            let steps = if a.recycle > 0 { s } else { s.max(1) };
            let m = evaluate_joint(&model, sub, &dev, a.presence_weight, steps)?;
            let secs = t0.elapsed().as_secs_f64();
            eprintln!("sweep steps {s}: per window {:.4} (raw {:.4}, {}) [{secs:.0}s]", m.cosine_src, m.cosine_src_raw, m.n_src);
            writeln!(sw, "{s}\t{:.5}\t{:.5}\t{}\t{secs:.1}\t{:.5}\t{:.5}", m.cosine_src, m.cosine_src_raw, m.n_src, m.share_mae, m.share_mae_amb)?;
            sw.flush()?;
        }
    }
    Ok(())
}
