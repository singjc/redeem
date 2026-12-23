//! Training loop: narrow-to-wide pairs built per batch on a background thread, a
//! [`DeconvModel`] trained with AdamW, and validation against the no-deconvolution baseline.

use std::fs::OpenOptions;
use std::io::Write;
use std::path::PathBuf;
use std::sync::{mpsc, Arc};
use std::time::Instant;

use anyhow::Result;
use candle_core::{DType, Device};
use candle_nn::{ops::sigmoid, AdamW, Optimizer, ParamsAdamW, VarBuilder, VarMap};
use rand::{rngs::StdRng, seq::SliceRandom, SeedableRng};
use rayon::prelude::*;

use crate::batch::{collate, Batch};
use crate::extract::Run;
use crate::model::{elution, loss, ms1_consistency, spectrum_cosine, DeconvModel, ModelConfig};
use redeem_properties::foundation::acquisition_context::InstrumentContextVocabulary;
use crate::library::{self, Library};
use crate::telemetry;
use crate::window::{overlay, pair, Params, Query, Sample};

#[derive(clap::Args, Debug, serde::Serialize)]
pub struct TrainArgs {
    /// Run stores of narrow-window DIA runs (comma-separated).
    #[arg(long, value_delimiter = ',', required = true)]
    pub store: Vec<PathBuf>,
    /// TSVs with columns precursor_id, mz, charge, rt (seconds), e.g. 1% FDR identifications:
    /// one per store, or one used for every store.
    #[arg(long, value_delimiter = ',', required = true)]
    pub queries: Vec<PathBuf>,
    /// Output directory (config.json, best/last.safetensors, metrics.tsv).
    #[arg(long)]
    pub out: PathBuf,
    /// Narrow windows merged per pair; each sample draws one of these.
    #[arg(long, value_delimiter = ',', default_value = "4,8,12")]
    pub merge: Vec<usize>,
    #[arg(long, default_value_t = 32)]
    pub scans: usize,
    #[arg(long, default_value_t = 10.0)]
    pub ppm: f64,
    #[arg(long, default_value_t = 3)]
    pub min_points: usize,
    #[arg(long, default_value_t = 32)]
    pub batch: usize,
    /// MS2 tracks kept per sample (most intense).
    #[arg(long, default_value_t = 2048)]
    pub max_tracks: usize,
    /// MS1 tracks kept per sample (precursor isotopes, then most intense).
    #[arg(long, default_value_t = 256)]
    pub max_ms1: usize,
    #[arg(long, default_value_t = 10)]
    pub epochs: usize,
    #[arg(long, default_value_t = 1e-3)]
    pub lr: f64,
    /// Loss weight per MS2 value: 0 = ln(1 + I), else I^power (per-sample normalised).
    #[arg(long, default_value_t = 0.0)]
    pub loss_power: f64,
    /// Weight of the spectrum term (1 - cosine of predicted to target own spectrum).
    #[arg(long, default_value_t = 1.0)]
    pub cosine_weight: f64,
    #[arg(long, default_value_t = 500)]
    pub warmup: usize,
    #[arg(long, default_value_t = 128)]
    pub dim: usize,
    #[arg(long, default_value_t = 4)]
    pub layers: usize,
    #[arg(long, default_value_t = 4)]
    pub heads: usize,
    /// Fraction of peptides held out for validation.
    #[arg(long, default_value_t = 0.1)]
    pub val_frac: f64,
    /// Validation samples evaluated per epoch.
    #[arg(long, default_value_t = 2048)]
    pub val_max: usize,
    #[arg(long, default_value_t = 0)]
    pub seed: u64,
    /// Start from these weights (with --epochs 0: evaluate only).
    #[arg(long)]
    pub init: Option<PathBuf>,
    /// "cpu" or a CUDA ordinal ("0").
    #[arg(long, default_value = "0")]
    pub device: String,
    #[arg(long, default_value_t = 100)]
    pub log_every: usize,
    /// Overlay augmentation instead of narrow-to-wide pairs (works on any DIA run): the
    /// precursor's windows plus the same windows shifted by +-[30, this] seconds as not-own
    /// signal. Combine with --library --peptide-target for peptide labels.
    #[arg(long)]
    pub overlay: Option<f64>,
    /// Like --overlay, but only for wide-window stores (median window > 4 Th, e.g. real QE or
    /// diaPASEF runs); narrow stores keep narrow-to-wide pairs, and validation uses only them.
    #[arg(long, conflicts_with = "overlay")]
    pub wide_overlay: Option<f64>,
    /// Fraction of training items made absent-precursor negatives: the query moved 120-600 s away
    /// from its elution, target all zero, so the model learns to return (almost) nothing when the
    /// precursor is not there. Every run reports the own-intensity fraction on such negatives.
    #[arg(long, default_value_t = 0.0)]
    pub negatives: f64,
    /// Stop after this many optimiser steps (few-shot fine-tuning with --init; 0: no limit).
    #[arg(long, default_value_t = 0)]
    pub max_steps: usize,
    /// Diffusion: validation shares are the mean of this many samples.
    #[arg(long, default_value_t = 1)]
    pub val_samples: usize,
    /// Diffusion over the shares with this many DDIM steps at inference (0: deterministic).
    /// With --init from a deterministic checkpoint, training starts from that model.
    #[arg(long, default_value_t = 0)]
    pub diffusion_steps: usize,
    /// Predicted fragment libraries from `dquartic library` (library-guided mode; comma-separated,
    /// merged by precursor id).
    #[arg(long, value_delimiter = ',')]
    pub library: Vec<PathBuf>,
    /// Diffuse the per-(track, cycle) own map (the original dquartic) instead of track shares.
    #[arg(long)]
    pub diffusion_map: bool,
    /// Predict the diffusion noise (eps, the original parameterisation); needs --diffusion-map.
    #[arg(long, requires = "diffusion_map")]
    pub eps: bool,
    /// Weight of the eps MSE (with --eps).
    #[arg(long, default_value_t = 1.0)]
    pub eps_weight: f64,
    /// Weight of the label-free MS1 consistency loss (1 - cosine of the summed predicted own MS2
    /// chromatogram to the precursor MS1 XIC).
    #[arg(long, default_value_t = 0.0)]
    pub ms1_weight: f64,
    /// Do not show the model the library (whether each MS2 track is a predicted fragment of the
    /// query). Shares then do not depend on the query's sequence, so pseudo-spectra from loose
    /// discovery candidates cannot be pulled towards the candidate peptide.
    #[arg(long)]
    pub no_lib_input: bool,
    /// Instrument-context vocabulary (foundation `instrument_context_vocab.tsv`) for an
    /// instrument token.
    #[arg(long)]
    pub instrument_vocab: Option<PathBuf>,
    /// Instrument-context keys (e.g. `Orbitrap Astral|hcd`), one per store or one for all.
    #[arg(long, value_delimiter = ',', requires = "instrument_vocab")]
    pub instrument: Vec<String>,
    /// Probability of replacing a sample's instrument context by its coarser parent (series,
    /// vendor, unknown), so related and unseen instruments share what was learned.
    #[arg(long, default_value_t = 0.1)]
    pub instrument_dropout: f64,
    /// With --library: peptide-specific target. Only own-window tracks whose elution has at least
    /// this cosine to the library-matched fragments count as own; samples without the peptide
    /// (fewer than 4 co-eluting matched fragments) are dropped.
    #[arg(long, requires = "library")]
    pub peptide_target: Option<f32>,
    /// Validation examples written to telemetry/epoch_NNN.json each epoch (0: off).
    #[arg(long, default_value_t = 8)]
    pub telemetry_examples: usize,
    /// Most intense MS2 tracks kept per telemetry example.
    #[arg(long, default_value_t = 300)]
    pub telemetry_tracks: usize,
}

fn fnv(s: &str) -> u64 {
    s.bytes().fold(0xcbf2_9ce4_8422_2325, |h, b| (h ^ b as u64).wrapping_mul(0x100_0000_01b3))
}

/// Builds collated CPU batches on a background thread, a few batches ahead.
#[derive(Clone)]
struct Loader {
    runs: Arc<Vec<Run>>,
    /// Per-run queries; items are `(run, query)` pairs.
    queries: Arc<Vec<Vec<Query>>>,
    items: Arc<Vec<(usize, usize)>>,
    /// Per-run instrument-context id and the vocabulary's parent ids (empty: no instrument).
    instruments: Arc<Vec<u32>>,
    parents: Arc<Vec<u32>>,
    instrument_dropout: f64,
    merges: Vec<usize>,
    overlay: Option<f64>,
    /// Per run: true for wide-window stores (overlay only, never validated).
    wide: Arc<Vec<bool>>,
    /// --wide-overlay: overlay only on wide stores.
    wide_only: bool,
    params: Params,
    batch: usize,
    max_tracks: usize,
    max_ms1: usize,
    library: Arc<Library>,
    peptide_target: Option<f32>,
    negatives: f64,
}

impl Loader {
    fn batches(&self, order: Vec<usize>, seed: u64) -> mpsc::Receiver<Batch> {
        let (tx, rx) = mpsc::sync_channel(4);
        let l = self.clone();
        std::thread::spawn(move || {
            for chunk in order.chunks(l.batch) {
                let samples: Vec<Sample> = chunk
                    .par_iter()
                    .filter_map(|&i| {
                        let h = (i as u64 ^ seed).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 32;
                        let merge = l.merges[h as usize % l.merges.len()];
                        let (ri, qi) = l.items[i];
                        let (run, q) = (&l.runs[ri], &l.queries[ri][qi]);
                        // Absent-precursor negative: same m/z and charge, 120-600 s off its elution.
                        let g = ((i as u64 ^ seed) ^ 0x5bd1_e995).wrapping_mul(0xff51_afd7_ed55_8ccd) >> 32;
                        let neg = (g % 10_000) as f64 / 10_000.0 < l.negatives;
                        let shifted;
                        let q = if neg {
                            let off = 120.0 + ((g >> 16) % 10_000) as f64 / 10_000.0 * 480.0;
                            shifted = Query { rt: q.rt + if g & (1 << 31) == 0 { off } else { -off }, ..q.clone() };
                            &shifted
                        } else {
                            q
                        };
                        let s = match l.overlay.filter(|_| l.wide[ri] || !l.wide_only) {
                            // Shift in +-[30, max] s, sign and size from the item hash.
                            Some(max) => {
                                let u = (h % 10_000) as f64 / 10_000.0;
                                let shift = 30.0 + u * (max - 30.0).max(0.0);
                                overlay(run, q, &l.params, if h & 1 == 0 { shift } else { -shift })
                            }
                            None => pair(run, q, &l.params, merge),
                        };
                        let mut s = s.filter(|s| !s.ms2.mz.is_empty())?;
                        s.library = l.library.get(&q.precursor_id).cloned().unwrap_or_default();
                        if let Some(&id) = l.instruments.get(ri) {
                            let drop = ((h >> 16) % 10_000) as f64 / 10_000.0 < l.instrument_dropout;
                            s.instrument = if drop { l.parents.get(id as usize).copied().unwrap_or(0) } else { id };
                        }
                        if neg {
                            s.ms2_target.fill(0.0);
                        } else if let Some(c) = l.peptide_target {
                            library::peptide_target(&mut s, c).then_some(())?;
                        }
                        Some(s)
                    })
                    .collect();
                if samples.is_empty() {
                    continue;
                }
                match collate(&samples, l.max_tracks, l.max_ms1, &Device::Cpu) {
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

#[derive(Debug, Default)]
struct Metrics {
    loss: f64,
    /// Share of MS2 intensity assigned to the wrong side: sum I |p - y| / sum I.
    misassigned: f64,
    /// The same with no deconvolution (p = 1).
    misassigned_raw: f64,
    /// The same with the elution-match heuristic: p = sigmoid(20 (best own-window MS1 cosine -
    /// best other MS1 cosine)) per track.
    misassigned_match: f64,
    /// Mean cosine of the predicted own spectrum (sum over cycles of I * p) to the target.
    cosine: f64,
    cosine_raw: f64,
    cosine_match: f64,
    /// Library rule on the wide window: share 1 for tracks whose XIC has cosine >= 0.8 to the summed
    /// library-matched tracks (the --peptide-target rule, without narrow-window data).
    cosine_lib: f64,
}

fn cosine(a: &[f64], b: &[f64]) -> f64 {
    let dot: f64 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let norm = |v: &[f64]| v.iter().map(|x| x * x).sum::<f64>().sqrt();
    let d = norm(a) * norm(b);
    if d > 0.0 { dot / d } else { 0.0 }
}

/// Mean share of the window's MS2 intensity assigned to the query: the model's presence signal.
fn own_fraction(model: &DeconvModel, val: &[Batch], dev: &Device) -> Result<f64> {
    let (mut sum, mut n) = (0.0, 0);
    for b in val {
        let b = b.to_device(dev)?;
        let p = sigmoid(&model.forward(&b)?)?;
        let lin = (b.ms2.exp()? - 1.0)?.relu()?.broadcast_mul(&b.ms2_mask.unsqueeze(2)?)?;
        let f: Vec<f32> = ((&lin * &p)?.sum((1, 2))? / (lin.sum((1, 2))? + 1e-6)?)?.to_vec1()?;
        sum += f.iter().map(|&x| x as f64).sum::<f64>();
        n += f.len();
    }
    Ok(sum / n.max(1) as f64)
}

/// `draws` > 1 (diffusion): shares are the mean of that many samples.
fn evaluate(model: &DeconvModel, val: &[Batch], dev: &Device, power: f64, draws: usize) -> Result<Metrics> {
    let mut m = Metrics::default();
    let (mut total, mut samples) = (0.0, 0usize);
    for b in val {
        let b = b.to_device(dev)?;
        let logits = model.forward(&b)?;
        m.loss += loss(&logits, &b, power)?.to_scalar::<f32>()? as f64 / val.len() as f64;
        let mut p = sigmoid(&logits)?;
        for _ in 1..draws {
            p = (p + sigmoid(&model.forward(&b)?)?)?;
        }
        let p: Vec<Vec<Vec<f32>>> = (p / draws.max(1) as f64)?.to_vec3()?;
        let x: Vec<Vec<Vec<f32>>> = b.ms2.to_vec3()?;
        let y: Vec<Vec<Vec<f32>>> = b.target.to_vec3()?;
        let mask: Vec<Vec<f32>> = b.ms2_mask.to_vec2()?;
        let lib: Vec<Vec<f32>> = b.ms2_lib.to_vec2()?;
        let (_, own, other) = elution(&b)?;
        let heur: Vec<Vec<f32>> = sigmoid(&((own - other)? * 20.0)?)?.squeeze(2)?.to_vec2()?;
        for s in 0..x.len() {
            let n = mask[s].iter().filter(|&&v| v > 0.0).count();
            let (mut own, mut pred, mut raw, mut matched) = (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);
            for k in 0..n {
                let q = heur[s][k] as f64;
                for c in 0..x[s][k].len() {
                    let (i, p, y) = (x[s][k][c].exp_m1() as f64, p[s][k][c] as f64, y[s][k][c] as f64);
                    m.misassigned += i * (p - y).abs();
                    m.misassigned_raw += i * (1.0 - y);
                    m.misassigned_match += i * (q - y).abs();
                    total += i;
                    own[k] += i * y;
                    pred[k] += i * p;
                    raw[k] += i;
                    matched[k] += i * q;
                }
            }
            m.cosine += cosine(&pred, &own);
            m.cosine_raw += cosine(&raw, &own);
            m.cosine_match += cosine(&matched, &own);
            let xic = |k: usize| x[s][k].iter().map(|v| v.exp_m1() as f64).collect::<Vec<f64>>();
            let mut reference = vec![0.0; x[s].first().map_or(0, |r| r.len())];
            for k in (0..n).filter(|&k| lib[s][k] > 0.0) {
                reference.iter_mut().zip(xic(k)).for_each(|(r, v)| *r += v);
            }
            let rule: Vec<f64> = (0..n).map(|k| if cosine(&xic(k), &reference) >= 0.8 { raw[k] } else { 0.0 }).collect();
            m.cosine_lib += cosine(&rule, &own);
            samples += 1;
        }
    }
    m.misassigned /= total.max(f64::MIN_POSITIVE);
    m.misassigned_raw /= total.max(f64::MIN_POSITIVE);
    m.misassigned_match /= total.max(f64::MIN_POSITIVE);
    m.cosine /= samples.max(1) as f64;
    m.cosine_raw /= samples.max(1) as f64;
    m.cosine_match /= samples.max(1) as f64;
    m.cosine_lib /= samples.max(1) as f64;
    Ok(m)
}

/// Linear warm-up, then cosine decay to 10 % of `lr`.
fn lr_at(step: usize, warmup: usize, total: usize, lr: f64) -> f64 {
    if step < warmup {
        return lr * step as f64 / warmup as f64;
    }
    let progress = (step - warmup) as f64 / (total.saturating_sub(warmup)).max(1) as f64;
    lr * (0.1 + 0.45 * (1.0 + (std::f64::consts::PI * progress.min(1.0)).cos()))
}

pub fn train(a: &TrainArgs) -> Result<()> {
    let dev = if a.device == "cpu" { Device::Cpu } else { Device::new_cuda(a.device.parse()?)? };
    std::fs::create_dir_all(&a.out)?;
    let t = Instant::now();
    let runs: Vec<Run> = a.store.iter().map(|p| Run::load(p)).collect::<Result<_>>()?;
    let read = |p: &PathBuf| -> Result<Vec<Query>> {
        Ok(csv::ReaderBuilder::new().delimiter(b'\t').from_path(p)?.deserialize().collect::<Result<_, _>>()?)
    };
    let files: Vec<Vec<Query>> = a.queries.iter().map(read).collect::<Result<_>>()?;
    anyhow::ensure!(files.len() == 1 || files.len() == runs.len(), "--queries: one file, or one per store");
    let queries: Vec<Vec<Query>> = (0..runs.len()).map(|r| files[r.min(files.len() - 1)].clone()).collect();
    // Split by peptide so charge states of one peptide stay on one side.
    let is_val = |q: &Query| {
        let peptide = q.precursor_id.split('/').next().unwrap_or("");
        (fnv(peptide) % 10_000) as f64 / 10_000.0 < a.val_frac
    };
    // Wide-window stores (only with --wide-overlay): median MS2 window wider than 4 Th.
    let wide: Vec<bool> = runs
        .iter()
        .map(|r| {
            let mut w: Vec<f64> = r.windows.iter().map(|w| w.hi - w.lo).collect();
            w.sort_by(f64::total_cmp);
            a.wide_overlay.is_some() && w.get(w.len() / 2).is_some_and(|&m| m > 4.0)
        })
        .collect();
    let items: Vec<(usize, usize)> =
        queries.iter().enumerate().flat_map(|(r, q)| (0..q.len()).map(move |i| (r, i))).collect();
    let (val_idx, train_idx): (Vec<usize>, Vec<usize>) = (0..items.len())
        .filter(|&i| !wide[items[i].0] || !is_val(&queries[items[i].0][items[i].1]))
        .partition(|&i| is_val(&queries[items[i].0][items[i].1]));
    eprintln!(
        "loaded {} store(s) ({} wide), {} train / {} val items ({:.1}s)",
        runs.len(),
        wide.iter().filter(|&&w| w).count(),
        train_idx.len(),
        val_idx.len(),
        t.elapsed().as_secs_f64()
    );

    let mut cfg = ModelConfig { diffusion_map: a.diffusion_map, eps: a.eps, no_lib: a.no_lib_input, ..ModelConfig::new(a.scans, a.dim, a.layers, a.heads, a.diffusion_steps) };
    let mut parents = Vec::new();
    if let Some(p) = &a.instrument_vocab {
        let vocab = InstrumentContextVocabulary::from_tsv(p)?;
        cfg.instrument_keys = vocab.keys().to_vec();
        cfg.instrument_spec = Some(vocab.spec().clone());
        parents = vocab.spec().parents.clone();
    }
    let instruments: Vec<u32> = match a.instrument.len() {
        0 => Vec::new(),
        n => {
            anyhow::ensure!(n == 1 || n == runs.len(), "--instrument: one key, or one per store");
            (0..runs.len()).map(|r| cfg.instrument_id(&a.instrument[r.min(n - 1)])).collect()
        }
    };
    for (k, id) in a.instrument.iter().zip(&instruments) {
        anyhow::ensure!(*id != 0 || k == "unknown", "instrument context '{k}' is not in the vocabulary");
    }
    std::fs::write(a.out.join("config.json"), serde_json::to_string_pretty(&cfg)?)?;
    std::fs::write(a.out.join("train_args.json"), serde_json::to_string_pretty(a)?)?;
    let vm = VarMap::new();
    let model = DeconvModel::new(&cfg, VarBuilder::from_varmap(&vm, DType::F32, &dev))?;
    if let Some(init) = &a.init {
        // Tolerant: variables missing from the file (e.g. new diffusion inputs) keep their init.
        let saved = candle_core::safetensors::load(init, &dev)?;
        let vars = vm.data().lock().unwrap();
        let missing: Vec<&String> = vars.keys().filter(|k| !saved.contains_key(*k)).collect();
        for (name, var) in vars.iter() {
            if let Some(t) = saved.get(name) {
                var.set(t)?;
            }
        }
        eprintln!("init from {}: {} variables kept their init {missing:?}", init.display(), missing.len());
    }
    let n_params: usize = vm.all_vars().iter().map(|v| v.elem_count()).sum();
    let mut opt = AdamW::new(vm.all_vars(), ParamsAdamW { lr: a.lr, weight_decay: 0.01, ..Default::default() })?;

    let mut library = Library::default();
    for p in &a.library {
        library.extend(library::load(p)?);
    }
    let loader = Loader {
        runs: Arc::new(runs),
        queries: Arc::new(queries),
        items: Arc::new(items),
        instruments: Arc::new(instruments),
        parents: Arc::new(parents),
        instrument_dropout: a.instrument_dropout,
        merges: a.merge.clone(),
        overlay: a.overlay.or(a.wide_overlay),
        wide: Arc::new(wide),
        wide_only: a.wide_overlay.is_some(),
        params: Params { scans: a.scans, ppm: a.ppm, min_points: a.min_points },
        batch: a.batch,
        max_tracks: a.max_tracks,
        max_ms1: a.max_ms1,
        library: Arc::new(library),
        peptide_target: a.peptide_target,
        negatives: a.negatives,
    };
    // Validation always scores real narrow-to-wide pairs, so overlay runs stay comparable.
    let val_loader = Loader { overlay: None, instrument_dropout: 0.0, negatives: 0.0, ..loader.clone() };
    // Validation spread over all stores (a fixed stride), so --val-max covers every dataset.
    let stride = (val_idx.len() / a.val_max.max(1)).max(1);
    let val_pick: Vec<usize> = val_idx.iter().step_by(stride).take(a.val_max).copied().collect();
    let val: Vec<Batch> = val_loader.batches(val_pick.clone(), 0).iter().collect();
    // The same items as absent-precursor negatives (first 512), for the presence check.
    let val_neg: Vec<Batch> =
        Loader { negatives: 1.0, ..val_loader.clone() }.batches(val_pick.iter().take(512).copied().collect(), 0).iter().collect();
    let mut log = OpenOptions::new().create(true).append(true).open(a.out.join("metrics.tsv"))?;
    writeln!(log, "epoch\tstep\ttrain_loss\tval_loss\tmisassigned\tmisassigned_raw\tmisassigned_match\tcosine\tcosine_raw\tcosine_match\tseconds\tcosine_lib")?;
    let report = |log: &mut std::fs::File, epoch: usize, step: usize, train: f64, m: &Metrics, secs: f64| -> Result<()> {
        eprintln!(
            "epoch {epoch}: val loss {:.4}, misassigned {:.1}% (raw {:.1}%, match {:.1}%), cosine {:.3} (raw {:.3}, match {:.3}, lib rule {:.3}) [{secs:.0}s]",
            m.loss,
            100.0 * m.misassigned,
            100.0 * m.misassigned_raw,
            100.0 * m.misassigned_match,
            m.cosine,
            m.cosine_raw,
            m.cosine_match,
            m.cosine_lib
        );
        writeln!(
            log,
            "{epoch}\t{step}\t{train:.5}\t{:.5}\t{:.5}\t{:.5}\t{:.5}\t{:.5}\t{:.5}\t{:.5}\t{secs:.1}\t{:.5}",
            m.loss, m.misassigned, m.misassigned_raw, m.misassigned_match, m.cosine, m.cosine_raw, m.cosine_match, m.cosine_lib
        )?;
        Ok(())
    };
    eprintln!("{n_params} parameters, {} val batches, device {dev:?}", val.len());
    let picks = telemetry::picks(val.len(), a.telemetry_examples);
    let snapshot = |epoch: usize, step: usize| {
        if picks.is_empty() {
            return;
        }
        let dir = a.out.join("telemetry");
        if let Err(e) = telemetry::write(&model, &val, &picks, a.telemetry_tracks, &dev, &dir, epoch, step) {
            eprintln!("telemetry warning: {e}");
        }
    };
    let mut steps_log = OpenOptions::new().create(true).append(true).open(a.out.join("steps.tsv"))?;
    writeln!(steps_log, "epoch\tstep\tloss\tlr\tsteps_per_s\tdata_wait")?;
    report(&mut log, 0, 0, f64::NAN, &evaluate(&model, &val, &dev, a.loss_power, a.val_samples)?, 0.0)?;
    let presence = |epoch: usize| -> Result<()> {
        let (pos, neg) = (own_fraction(&model, &val, &dev)?, own_fraction(&model, &val_neg, &dev)?);
        eprintln!("epoch {epoch}: own intensity fraction {pos:.3} for real queries, {neg:.3} for absent ones");
        Ok(())
    };
    presence(0)?;
    snapshot(0, 0);

    let mut total = a.epochs * train_idx.len().div_ceil(a.batch);
    if a.max_steps > 0 {
        total = total.min(a.max_steps);
    }
    let (mut step, mut best) = (0, f64::INFINITY);
    let mut rng = StdRng::seed_from_u64(a.seed);
    let t = Instant::now();
    for epoch in 1..=a.epochs {
        if step >= total {
            break;
        }
        let mut order = train_idx.clone();
        order.shuffle(&mut rng);
        let (mut acc, mut k, mut epoch_loss, mut epoch_k) = (0.0, 0, 0.0, 0);
        let (mut tick, mut waited) = (Instant::now(), 0.0);
        let rx = loader.batches(order, epoch as u64);
        loop {
            let w = Instant::now();
            let Ok(b) = rx.recv() else { break };
            waited += w.elapsed().as_secs_f64();
            step += 1;
            opt.set_learning_rate(lr_at(step, a.warmup, total, a.lr));
            let b = b.to_device(&dev)?;
            let (logits, eps_loss) = model.train_logits(&b)?;
            let mut l = (loss(&logits, &b, a.loss_power)? + spectrum_cosine(&logits, &b)?.affine(-a.cosine_weight, a.cosine_weight)?)?;
            if let Some(e) = eps_loss {
                l = (l + (e * a.eps_weight)?)?;
            }
            if a.ms1_weight > 0.0 {
                l = (l + (ms1_consistency(&logits, &b)? * a.ms1_weight)?)?;
            }
            opt.backward_step(&l)?;
            let l = l.to_scalar::<f32>()? as f64;
            (acc, k, epoch_loss, epoch_k) = (acc + l, k + 1, epoch_loss + l, epoch_k + 1);
            if step >= total {
                break;
            }
            if step % a.log_every == 0 {
                let secs = tick.elapsed().as_secs_f64().max(1e-9);
                let (loss_avg, rate, wait) = (acc / k as f64, k as f64 / secs, waited / secs);
                eprintln!(
                    "epoch {epoch} step {step}/{total}: loss {loss_avg:.4}, {rate:.2} steps/s, {:.0}% waiting for data",
                    100.0 * wait
                );
                let lr = lr_at(step, a.warmup, total, a.lr);
                writeln!(steps_log, "{epoch}\t{step}\t{loss_avg:.5}\t{lr:.3e}\t{rate:.3}\t{wait:.3}")?;
                (acc, k, tick, waited) = (0.0, 0, Instant::now(), 0.0);
            }
        }
        let m = evaluate(&model, &val, &dev, a.loss_power, a.val_samples)?;
        report(&mut log, epoch, step, epoch_loss / epoch_k.max(1) as f64, &m, t.elapsed().as_secs_f64())?;
        presence(epoch)?;
        snapshot(epoch, step);
        vm.save(a.out.join("last.safetensors"))?;
        // Best = highest validation cosine to the narrow-window truth.
        if -m.cosine < best {
            best = -m.cosine;
            vm.save(a.out.join("best.safetensors"))?;
        }
    }
    Ok(())
}
