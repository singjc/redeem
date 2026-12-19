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
use crate::joint::{collate_joint, joint_extract, refine_assignment, AssignmentRefinerConfig, Candidate, JointConfig, JointModel, JointSample};
use rand::{rngs::StdRng, SeedableRng};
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
    /// Override assignment-space refinement passes (0 uses the model config).
    #[arg(long)]
    pub refinement_steps: Option<usize>,
    /// Override stochastic assignment-logit noise (0 is deterministic).
    #[arg(long)]
    pub refinement_noise: Option<f32>,
    /// Number of independent assignment samples. The first sample is always deterministic when noise is zero.
    #[arg(long, default_value_t = 1)]
    pub refinement_samples: usize,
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
    let cfg: JointConfig = serde_json::from_slice(&std::fs::read(a.model.join("config.json")).context("model config.json")?)?;
    let mut vm = VarMap::new();
    let model = JointModel::new(&cfg, VarBuilder::from_varmap(&vm, DType::F32, &dev))?;
    vm.load(a.model.join(&a.weights))?;
    let run = Run::load(&a.store)?;
    let queries: Vec<Query> = csv::ReaderBuilder::new().delimiter(b'\t').from_path(&a.queries)?.deserialize().collect::<Result<_, _>>()?;
    let p = Params { scans: cfg.scans, ppm: a.ppm, min_points: a.min_points };
    let t = cfg.scans;
    let refine = AssignmentRefinerConfig {
        steps: a.refinement_steps.unwrap_or(cfg.refinement_steps),
        noise: a.refinement_noise.unwrap_or(cfg.refinement_noise),
    };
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
    for chunk in blocks.chunks(a.batch) {
        let samples: Vec<JointSample> = chunk.par_iter().filter_map(|(wi, rt, c)| joint_extract(&run, *wi, *rt, c.clone(), &p)).collect();
        if samples.is_empty() {
            continue;
        }
        let b = collate_joint(&samples, a.max_tracks, a.max_ms1, &Device::Cpu)?.to_device(&dev)?;
        let out = model.forward(&b)?;
        let mut share: Vec<Vec<Vec<Vec<f32>>>> = {
            let s = out.log_shares.exp()?;
            let (bs, n, tt, k1) = s.dims4()?;
            let flat: Vec<f32> = s.flatten_all()?.to_vec1()?;
            (0..bs).map(|i| (0..n).map(|k| (0..tt).map(|c| flat[((i * n + k) * tt + c) * k1..((i * n + k) * tt + c + 1) * k1].to_vec()).collect()).collect()).collect()
        };
        if refine.steps > 0 {
            let mut rng = StdRng::seed_from_u64(0);
            for sample in &mut share {
                for track in sample {
                    for cycle in track {
                        refine_assignment(cycle, refine, &mut rng);
                    }
                }
            }
        }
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
                let (mut out_mz, mut out_int, mut out_share) = (vec![], vec![], vec![]);
                for k in 0..n {
                    let (mut pred, mut raw) = (0.0f64, 0.0f64);
                    for cy in 0..t {
                        let v = x[i][k][cy].exp_m1() as f64;
                        pred += v * share[i][k][cy][ci] as f64;
                        raw += v;
                    }
                    let mean = (pred / raw.max(f64::MIN_POSITIVE)) as f32;
                    if mean >= a.min_share && pred > 0.0 {
                        out_mz.push(mz2[i][k]);
                        out_int.push(pred as f32);
                        out_share.push(mean);
                    }
                }
                let iso: Vec<usize> = (0..s.ms1.mz.len()).filter(|&m| is_isotope(c, s.ms1.mz[m])).collect();
                rows.id.push(c.id.clone());
                rows.mz.push(c.mz);
                rows.charge.push(c.charge);
                rows.query_rt.push(c.rt);
                rows.rt.push(s.rt.clone());
                rows.ms2_share_sd.push(vec![0.0; out_mz.len()]);
                rows.ms2_mz.push(out_mz);
                rows.ms2_int.push(out_int);
                rows.ms2_share.push(out_share);
                rows.ms1_mz.push(iso.iter().map(|&m| s.ms1.mz[m]).collect());
                rows.ms1_int.push(iso.iter().map(|&m| s.ms1.int[m * t..(m + 1) * t].iter().sum()).collect());
                rows.presence.push(presence[i][ci]);
            }
        }
    }
    write_outputs(&rows, &a.out, a.mgf.as_deref(), a.mzml.as_deref())?;
    eprintln!("deconvoluted {} of {} candidates in {:.1}s -> {}", rows.mz.len(), queries.len(), t0.elapsed().as_secs_f64(), a.out.display());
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
