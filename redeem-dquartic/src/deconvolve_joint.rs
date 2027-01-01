//! Inference with the joint candidate model: every window as acquired is cut into tiles of T
//! cycles (stride `--stride`), each candidate (MS1 feature or library query) goes to the tile
//! whose centre is closest to its apex, and all candidates of a tile are deconvoluted together.
//! Output: the same Parquet / MGF / mzML as `deconvolve`, plus a `presence` column.

use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result};
use candle_core::{DType, Device};
use candle_nn::{ops::sigmoid, VarBuilder, VarMap};
use rayon::prelude::*;

use crate::batch::{ISOTOPE_DA, ISOTOPE_PPM};
use crate::deconvolve::{write_outputs, Rows};
use crate::extract::Run;
use crate::joint::{collate_joint, joint_extract, Candidate, JointConfig, JointModel, JointSample};
use crate::window::{covers, Params, Query};

#[derive(clap::Args, Debug)]
pub struct DeconvolveJointArgs {
    #[arg(long)]
    pub store: PathBuf,
    /// TSV with columns precursor_id, mz, charge, rt (seconds): MS1 features and/or library queries.
    #[arg(long)]
    pub queries: PathBuf,
    /// `train-joint` output directory.
    #[arg(long)]
    pub model: PathBuf,
    #[arg(long, default_value = "best.safetensors")]
    pub weights: String,
    #[arg(long)]
    pub out: PathBuf,
    #[arg(long)]
    pub mgf: Option<PathBuf>,
    #[arg(long)]
    pub mzml: Option<PathBuf>,
    /// Tile stride in cycles (default: half the model's cycles).
    #[arg(long)]
    pub stride: Option<usize>,
    /// Candidates per tile; busier tiles are split into several blocks.
    #[arg(long, default_value_t = 64)]
    pub max_candidates: usize,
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
    /// Drop deconvoluted MS2 peaks below this mean share.
    #[arg(long, default_value_t = 0.05)]
    pub min_share: f32,
    /// Drop candidates below this presence probability.
    #[arg(long, default_value_t = 0.0)]
    pub min_presence: f32,
    /// Predicted fragment library: candidates with an entry get it as a hint (targeted mode).
    #[arg(long)]
    pub library: Option<PathBuf>,
    /// Diffusion/refinement steps (defaults to the model config's sample_steps).
    #[arg(long)]
    pub steps: Option<usize>,
    /// Number of stochastic diffusion samples.
    #[arg(long, default_value_t = 1)]
    pub samples: usize,
    /// Diffusion noise scale (defaults to the model config's noise).
    #[arg(long)]
    pub noise: Option<f32>,
    /// Design-2 sampler stochasticity override (0: DDIM, 1: ancestral; default: model config).
    #[arg(long)]
    pub eta: Option<f32>,
    /// With --samples > 1, write every chain as its own spectrum (id suffixed `#s<j>`) instead
    /// of the chain mean: multiple hypotheses per candidate, for the search engine to choose.
    #[arg(long, default_value_t = false)]
    pub emit_chains: bool,
    /// Drop candidates whose intensity-weighted mean peak CV exceeds this value.
    #[arg(long)]
    pub max_peak_cv: Option<f32>,
    /// Drop candidates whose chains exceed the total-share floor less often than this fraction.
    #[arg(long, default_value_t = 0.0)]
    pub min_agreement: f32,
    /// Fraction of stochastic chains in which the intensity-weighted candidate share exceeds --min-share.
    #[arg(long, default_value_t = 0.05)]
    pub agreement_floor: f32,
    #[arg(long, default_value = "0")]
    pub device: String,
}

/// Blocks `(window, tile centre RT, candidates)`: each candidate goes to the first window
/// covering it and the tile whose centre scan is closest to its apex.
fn tiles(run: &Run, queries: &[Query], t: usize, stride: usize, cap: usize) -> Vec<(usize, f64, Vec<Candidate>)> {
    let mut by_tile: std::collections::BTreeMap<(usize, usize), Vec<Candidate>> = Default::default();
    for q in queries {
        let Some(wi) = run.windows.iter().position(|w| covers(w, q.mz) && w.scans.len() >= t) else { continue };
        let scans = &run.windows[wi].scans;
        let i = scans.partition_point(|s| s.rt < q.rt).min(scans.len() - 1);
        let centres = (scans.len() - t) / stride + 1;
        let tile = ((i.saturating_sub(t / 2) as f64 / stride as f64).round() as usize).min(centres - 1);
        let c = Candidate { id: q.precursor_id.clone(), mz: q.mz, charge: q.charge, rt: q.rt, source: None, library: Vec::new() };
        by_tile.entry((wi, tile)).or_default().push(c);
    }
    let mut out = Vec::new();
    for ((wi, tile), cands) in by_tile {
        let rt = run.windows[wi].scans[tile * stride + t / 2].rt;
        out.extend(cands.chunks(cap.max(1)).map(|c| (wi, rt, c.to_vec())));
    }
    out
}

/// True if `mz` is isotope 0..=3 of the candidate.
fn is_isotope(c: &Candidate, mz: f32) -> bool {
    let iso = (mz as f64 - c.mz) * c.charge as f64 / ISOTOPE_DA;
    let off_da = (iso.round() - iso).abs() * ISOTOPE_DA / c.charge.max(1) as f64;
    off_da < ISOTOPE_PPM * 1e-6 * mz as f64 && (-0.5..=3.5).contains(&iso)
}

pub fn deconvolve_joint(a: &DeconvolveJointArgs) -> Result<()> {
    let dev = if a.device == "cpu" { Device::Cpu } else { Device::new_cuda(a.device.parse()?)? };
    let t0 = Instant::now();
    let mut cfg: JointConfig = serde_json::from_slice(&std::fs::read(a.model.join("config.json")).context("model config.json")?)?;
    // Recycling models default to their trained pass count, diffusion models to their sampler steps.
    let steps = a.steps.unwrap_or(if cfg.recycle > 0 { cfg.recycle } else { cfg.sample_steps });
    if let Some(noise) = a.noise {
        cfg.noise = noise;
    }
    if let Some(eta) = a.eta {
        cfg.eta = eta;
    }
    let mut vm = VarMap::new();
    let model = JointModel::new(&cfg, VarBuilder::from_varmap(&vm, DType::F32, &dev))?;
    vm.load(a.model.join(&a.weights))?;
    let run = Run::load(&a.store)?;
    let queries: Vec<Query> = csv::ReaderBuilder::new().delimiter(b'\t').from_path(&a.queries)?.deserialize().collect::<Result<_, _>>()?;
    let p = Params { scans: cfg.scans, ppm: a.ppm, min_points: a.min_points };
    let t = cfg.scans;
    let mut blocks = tiles(&run, &queries, t, a.stride.unwrap_or(t / 2).max(1), a.max_candidates);
    if let Some(path) = &a.library {
        let lib = crate::library::load(path)?;
        let cands = blocks.iter_mut().flat_map(|b| b.2.iter_mut());
        let hinted = cands.filter_map(|c| lib.get(&c.id).map(|l| c.library = l.clone())).count();
        eprintln!("library hints for {hinted} candidates");
    }
    let n_cand: usize = blocks.iter().map(|b| b.2.len()).sum();
    eprintln!("{} candidates in {} blocks ({:.1}s)", n_cand, blocks.len(), t0.elapsed().as_secs_f64());

    let mut rows = Rows::default();
    let mut uncertainty_rows: Vec<(String, f32, f32)> = Vec::new();
    for chunk in blocks.chunks(a.batch) {
        let samples: Vec<JointSample> = chunk.par_iter().filter_map(|(wi, rt, c)| joint_extract(&run, *wi, *rt, c.clone(), &p)).collect();
        if samples.is_empty() {
            continue;
        }
        let b = collate_joint(&samples, a.max_tracks, a.max_ms1, &Device::Cpu)?.to_device(&dev)?;
        // One set of chains feeds both the mean/variance and the per-candidate agreement.
        let chains = model.infer_chains(&b, steps, a.samples.max(1), 0)?;
        let (out, uncertainty) = JointModel::summarise_chains(&chains)?;
        let chain_flat: Option<(Vec<Vec<f32>>, (usize, usize, usize))> = if chains.len() > 1 {
            let dims = { let (_, cn, ct, ck) = chains[0].log_shares.dims4()?; (cn, ct, ck) };
            Some((chains.iter().map(|c| c.log_shares.exp()?.flatten_all()?.to_vec1()).collect::<candle_core::Result<_>>()?, dims))
        } else {
            None
        };
        let variance: Option<Vec<Vec<Vec<f32>>>> = uncertainty.map(|u| u.to_vec3()).transpose()?;
        let to4 = |ls: &candle_core::Tensor| -> Result<Vec<Vec<Vec<Vec<f32>>>>> {
            let s = ls.exp()?;
            let (bs, n, tt, k1) = s.dims4()?;
            let flat: Vec<f32> = s.flatten_all()?.to_vec1()?;
            Ok((0..bs).map(|i| (0..n).map(|k| (0..tt).map(|c| flat[((i * n + k) * tt + c) * k1..((i * n + k) * tt + c + 1) * k1].to_vec()).collect()).collect()).collect())
        };
        // One view per written spectrum: the chain mean, or every chain with --emit-chains.
        let views: Vec<(String, Vec<Vec<Vec<Vec<f32>>>>)> = if a.emit_chains && chains.len() > 1 {
            chains.iter().enumerate().map(|(j, c)| Ok((format!("#s{j}"), to4(&c.log_shares)?))).collect::<Result<_>>()?
        } else {
            vec![(String::new(), to4(&out.log_shares)?)]
        };
        let presence: Vec<Vec<f32>> = sigmoid(&out.presence)?.to_vec2()?;
        let x: Vec<Vec<Vec<f32>>> = b.ms2.to_vec3()?;
        let mz2: Vec<Vec<f32>> = b.ms2_mz.to_vec2()?;
        let mask: Vec<Vec<f32>> = b.ms2_mask.to_vec2()?;
        for (i, s) in samples.iter().enumerate() {
            let n = mask[i].iter().filter(|&&m| m > 0.0).count();
            for (ci, c) in s.candidates.iter().enumerate() {
                if presence[i][ci] < a.min_presence {
                    continue;
                }
                for (suffix, share) in &views {
                let (mut out_mz, mut out_int, mut out_share, mut out_sd, mut out_cv) = (vec![], vec![], vec![], vec![], vec![]);
                let mut total_pred = 0.0f64;
                let mut total_raw = 0.0f64;
                for k in 0..n {
                    for cy in 0..t {
                        let v = x[i][k][cy].exp_m1() as f64;
                        total_raw += v;
                        total_pred += v * share[i][k][cy][ci] as f64;
                    }
                }
                let total_mean = (total_pred / total_raw.max(f64::MIN_POSITIVE)) as f32;
                let agreement = if let Some((flats, (cn, ct, ck))) = &chain_flat {
                    let agreeing = flats.iter().filter(|flat| {
                        let mut p = 0.0f64;
                        for k in 0..n { for cy in 0..t {
                            p += x[i][k][cy].exp_m1() as f64 * flat[((i * cn + k) * ct + cy) * ck + ci] as f64;
                        } }
                        (p / total_raw.max(f64::MIN_POSITIVE)) as f32 >= a.agreement_floor
                    }).count();
                    agreeing as f32 / flats.len() as f32
                } else if total_mean >= a.agreement_floor { 1.0 } else { 0.0 };
                let mut weighted_cv = 0.0f64;
                let mut weight_sum = 0.0f64;
                for k in 0..n {
                    let (mut pred, mut raw) = (0.0f64, 0.0f64);
                    for cy in 0..t { let v = x[i][k][cy].exp_m1() as f64; pred += v * share[i][k][cy][ci] as f64; raw += v; }
                    let mean = (pred / raw.max(f64::MIN_POSITIVE)) as f32;
                    if mean >= a.min_share && pred > 0.0 {
                        out_mz.push(mz2[i][k]); out_int.push(pred as f32); out_share.push(mean);
                        let sd = variance.as_ref().and_then(|vv| vv.get(i)).and_then(|v| v.get(k)).and_then(|v| v.get(ci)).copied().unwrap_or(0.0).max(0.0).sqrt();
                        out_sd.push(sd); out_cv.push(sd / mean.max(f32::MIN_POSITIVE));
                        let w = pred / total_pred.max(f64::MIN_POSITIVE); weighted_cv += w * (sd / mean.max(f32::MIN_POSITIVE)) as f64; weight_sum += w;
                    }
                }
                let spectrum_cv = (weighted_cv / weight_sum.max(f64::MIN_POSITIVE)) as f32;
                if a.max_peak_cv.is_some_and(|limit| out_cv.iter().any(|&v| v > limit)) || agreement < a.min_agreement { continue; }
                let iso: Vec<usize> = (0..s.ms1.mz.len()).filter(|&m| is_isotope(c, s.ms1.mz[m])).collect();
                rows.id.push(format!("{}{}", c.id, suffix));
                rows.mz.push(c.mz);
                rows.charge.push(c.charge);
                rows.query_rt.push(c.rt);
                rows.rt.push(s.rt.clone());
                rows.ms2_share_sd.push(out_sd);
                rows.ms2_mz.push(out_mz);
                rows.ms2_int.push(out_int);
                rows.ms2_share.push(out_share);
                rows.ms1_mz.push(iso.iter().map(|&m| s.ms1.mz[m]).collect());
                rows.ms1_int.push(iso.iter().map(|&m| s.ms1.int[m * t..(m + 1) * t].iter().sum()).collect());
                rows.presence.push(presence[i][ci]);
                uncertainty_rows.push((format!("{}{}", c.id, suffix), spectrum_cv, agreement));
                }
            }
        }
    }
    write_outputs(&rows, &a.out, a.mgf.as_deref(), a.mzml.as_deref())?;
    let mut metrics = String::from("precursor_id\tspectrum_cv\tagreement\n");
    for (id, cv, agreement) in uncertainty_rows { metrics.push_str(&format!("{id}\t{cv:.8}\t{agreement:.8}\n")); }
    std::fs::write(a.out.with_extension("uncertainty.tsv"), metrics)?;
    eprintln!("deconvoluted {} of {} candidates in {:.1}s (steps={}, samples={}, noise={:.4}) -> {}", rows.mz.len(), queries.len(), t0.elapsed().as_secs_f64(), steps, a.samples, cfg.noise, a.out.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::extract::{Scan, Window};

    #[test]
    fn tiles_assign_each_candidate_once() {
        let w = |lo: f64| Window { lo, hi: lo + 8.0, scans: (0..100).map(|i| Scan::new(i as f64, vec![])).collect() };
        let run = Run { ms1: vec![], windows: vec![w(400.0), w(408.0)] };
        let q = |id: &str, mz: f64, rt: f64| Query { precursor_id: id.into(), mz, charge: 2, rt };
        let queries = vec![q("a", 401.0, 16.0), q("b", 402.0, 17.0), q("c", 410.0, 50.0), q("d", 700.0, 5.0), q("e", 401.0, 99.0)];
        let blocks = tiles(&run, &queries, 32, 16, 1);
        // a and b share window 0, tile 0 (centre scan 16), split by the cap of 1; c is window 1,
        // tile 2 (centre 48); e clamps to the last tile (centre 80); d is outside every window.
        let got: Vec<(usize, f64, Vec<&str>)> = blocks.iter().map(|(w, rt, c)| (*w, *rt, c.iter().map(|c| c.id.as_str()).collect())).collect();
        assert_eq!(got, vec![(0, 16.0, vec!["a"]), (0, 16.0, vec!["b"]), (0, 80.0, vec!["e"]), (1, 48.0, vec!["c"])]);
    }
}
