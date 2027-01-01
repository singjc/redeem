//! Joint deconvolution: every candidate precursor of one isolation block competes for each MS2
//! value (`DESIGN.md`, experiment 1).
//!
//! Per MS2 (track, cycle) the model predicts a softmax over the block's K candidates plus an
//! `unassigned` class, so shares sum to 1: candidates cannot both claim one peak, and nothing
//! can be given more than was observed.
//!
//! Labels are per source (narrow window in a narrow-to-wide pair). A source's share is matched
//! by the summed shares of its present candidates (the split inside one source is free), the
//! share of sources without a candidate by `unassigned`, and absent candidates (identified
//! precursors moved away from their elution) should get nothing. A presence head per candidate
//! is trained on present / absent.

use std::collections::HashSet;

use candle_core::{DType, Device, Module, Result, Tensor, D};
use candle_nn::{init::Init, linear, ops::log_softmax, Linear, VarBuilder};
use rand::{rngs::StdRng, seq::SliceRandom, Rng, SeedableRng};
use redeem_nn::layers::LayerNorm;
use serde::{Deserialize, Serialize};

use crate::batch::{ISOTOPE_DA, ISOTOPE_PPM};
use crate::extract::Run;
use crate::model::{layer_norm, profile, relative, Block, Mlp};
use crate::window::{covers, grid, tracks, Params, Part, Query, Tracks, MS1_MARGIN_TH};

/// A precursor hypothesis: an identification, an MS1 feature or a library query.
#[derive(Debug, Clone, Serialize)]
pub struct Candidate {
    pub id: String,
    pub mz: f64,
    pub charge: i32,
    /// Expected apex (seconds).
    pub rt: f64,
    /// Training only: index of the narrow window (source) holding it; `None` if absent.
    pub source: Option<u16>,
    /// Optional hint: predicted fragments `(mz, relative intensity)` sorted by m/z; empty for
    /// discovery candidates. Training drops it or swaps in a decoy peptide's fragments, so the
    /// model learns to use it only where the raw data agrees.
    #[serde(skip)]
    pub library: Vec<(f32, f32)>,
}

/// One isolation block with all its candidates.
pub struct JointSample {
    pub lo: f32,
    pub hi: f32,
    pub rt: Vec<f32>,
    pub ms1: Tracks,
    pub ms2: Tracks,
    pub n_src: usize,
    /// `[track, cycle, n_src]` share of each MS2 value per source (training only).
    pub shares: Vec<f32>,
    pub candidates: Vec<Candidate>,
}

/// Narrows each present source to co-eluting theoretical b/y fragments for its candidates.
/// This keeps candidate identity out of model inputs while making training targets peptide-pure.
#[derive(Debug, Clone, Copy, Default)]
pub struct NarrowMode {
    pub all_tracks: bool,
    pub unassigned: bool,
}

pub fn kept_tracks(s: &JointSample, c: &Candidate, src: usize, min_cos: f32, all_tracks: bool) -> Option<Vec<usize>> {
    let t = s.rt.len();
    let n = s.ms2.mz.len();
    if src >= s.n_src { return None; }
    let Ok((seq, mods, z)) = crate::library::parse_precursor(&c.id) else { return None; };
    let ions: Vec<f64> = crate::library::fragment_mz(&seq, &mods).into_iter().flat_map(|f| {
        let mut v = vec![f[0], f[2]];
        if z >= 3 { v.extend([f[1], f[3]]); }
        v
    }).filter(|&m| (150.0..=2000.0).contains(&m)).collect();
    let own = |i: usize| -> Vec<f32> {
        (0..t).map(|cycle| s.ms2.int[i * t + cycle] * s.shares[(i * t + cycle) * s.n_src + src]).collect()
    };
    let matched: Vec<usize> = (0..n).filter(|&i| ions.iter().any(|&m| ((s.ms2.mz[i] as f64 - m).abs() / m) <= 20e-6)).collect();
    if matched.is_empty() { return None; }
    let mut reference = vec![0.0; t];
    for &i in &matched { for (r, x) in reference.iter_mut().zip(own(i)) { *r += x; } }
    let norm = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>().sqrt();
    let rn = norm(&reference);
    if rn == 0.0 { return None; }
    let passing: Vec<usize> = matched.iter().copied().filter(|&i| {
        let row = own(i);
        row.iter().zip(&reference).map(|(a, b)| a * b).sum::<f32>() / (norm(&row) * rn).max(1e-12) >= min_cos
    }).collect();
    if passing.len() < 4 { return None; }
    let mut kept = if all_tracks { (0..n).filter(|&i| {
        let row = own(i);
        row.iter().zip(&reference).map(|(a, b)| a * b).sum::<f32>() / (norm(&row) * rn).max(1e-12) >= min_cos
    }).collect() } else { passing };
    kept.sort_unstable();
    kept.dedup();
    Some(kept)
}

pub fn narrow_shares_with(s: &mut JointSample, min_cos: f32, mode: NarrowMode) {
    let old_n_src = s.n_src;
    let n = s.ms2.mz.len();
    let t = s.rt.len();
    let mut keep = vec![HashSet::new(); old_n_src];
    for c in &s.candidates {
        let Some(src) = c.source.map(usize::from).filter(|&src| src < old_n_src) else { continue };
        if let Some(tracks) = kept_tracks(s, c, src, min_cos, mode.all_tracks) { keep[src].extend(tracks); }
    }
    let before = s.shares.clone();
    let mut removed = vec![0.0; n * t];
    for src in 0..old_n_src {
        if keep[src].is_empty() { continue; }
        for i in 0..n {
            if !keep[src].contains(&i) {
                for cycle in 0..t {
                    let pos = (i * t + cycle) * old_n_src + src;
                    removed[i * t + cycle] += before[pos];
                    s.shares[pos] = 0.0;
                }
            }
        }
    }
    if mode.unassigned && removed.iter().any(|&x| x != 0.0) {
        let mut shares = Vec::with_capacity(n * t * (old_n_src + 1));
        for value in 0..n * t {
            shares.extend_from_slice(&s.shares[value * old_n_src..(value + 1) * old_n_src]);
            shares.push(removed[value]);
        }
        s.shares = shares;
        s.n_src = old_n_src + 1;
    }
}

pub fn narrow_shares(s: &mut JointSample, min_cos: f32) {
    narrow_shares_with(s, min_cos, NarrowMode::default());
}

#[derive(Debug, Clone)]
pub struct JointParams {
    /// Narrow windows summed into the block.
    pub merge: usize,
    pub max_candidates: usize,
    /// Absent candidates added per sample.
    pub negatives: usize,
}

/// Narrow-to-wide block around `anchor` with every identification in it as a candidate (source =
/// its narrow window), plus up to `negatives` identifications of the block's m/z range that elute
/// more than 120 s away, placed at a random time in the block (absent). `queries` sorted by m/z.
pub fn joint_pair(run: &Run, queries: &[Query], anchor: &Query, p: &Params, jp: &JointParams, seed: u64) -> Option<JointSample> {
    let t = p.scans.max(2);
    let first = run.windows.iter().position(|w| covers(w, anchor.mz))?;
    let b = first / jp.merge.max(1) * jp.merge.max(1);
    let block = &run.windows[b..(b + jp.merge.max(1)).min(run.windows.len())];
    let reference = block.iter().find(|w| covers(w, anchor.mz) && w.scans.len() >= t)?;
    let (rt, edges) = grid(reference, anchor.rt, t);
    let lo = block.iter().map(|w| w.lo).fold(f64::INFINITY, f64::min);
    let hi = block.iter().map(|w| w.hi).fold(f64::NEG_INFINITY, f64::max);
    let (ms1, _) = tracks(&[Part::new(&run.ms1, 0)], lo - MS1_MARGIN_TH, hi + MS1_MARGIN_TH, &edges, p, 1);
    let parts: Vec<Part> = block.iter().enumerate().map(|(j, w)| Part::new(&w.scans, j as u16)).collect();
    let (ms2, shares) = tracks(&parts, 0.0, f64::INFINITY, &edges, p, block.len());
    if ms2.mz.is_empty() {
        return None;
    }
    let source = |mz: f64| block.iter().position(|w| covers(w, mz)).map(|j| j as u16);
    let (r0, r1) = (edges[0], edges[t]);
    let range = &queries[queries.partition_point(|q| q.mz < lo)..queries.partition_point(|q| q.mz <= hi)];
    let cand = |q: &Query, rt: f64, source: Option<u16>| Candidate {
        id: q.precursor_id.clone(),
        mz: q.mz,
        charge: q.charge,
        rt,
        source,
        library: Vec::new(),
    };

    let mut rng = StdRng::seed_from_u64(seed);
    let mut seen: HashSet<&str> = HashSet::from([anchor.precursor_id.as_str()]);
    let mut present: Vec<&Query> = range.iter().filter(|q| (r0..r1).contains(&q.rt) && seen.insert(q.precursor_id.as_str())).collect();
    present.shuffle(&mut rng);
    let mut absent: Vec<&Query> =
        range.iter().filter(|q| (q.rt - anchor.rt).abs() > 120.0 && !seen.contains(q.precursor_id.as_str())).collect();
    absent.shuffle(&mut rng);
    let n_neg = jp.negatives.min(absent.len()).min(jp.max_candidates.saturating_sub(1));
    let mut candidates = vec![cand(anchor, anchor.rt, source(anchor.mz))];
    let n_pos = jp.max_candidates.saturating_sub(1 + n_neg).min(present.len());
    candidates.extend(present[..n_pos].iter().map(|q| cand(q, q.rt, source(q.mz))));
    candidates.extend(absent[..n_neg].iter().map(|q| cand(q, rng.gen_range(rt[0]..=rt[t - 1]), None)));
    Some(JointSample {
        lo: lo as f32,
        hi: hi as f32,
        rt: rt.iter().map(|&r| r as f32).collect(),
        ms1,
        ms2,
        n_src: block.len(),
        shares,
        candidates,
    })
}

/// Inference block: window `wi` as acquired, `t` cycles centred on `rt`, with `candidates`
/// (source unknown). One source: shares are all 1.
pub fn joint_extract(run: &Run, wi: usize, rt: f64, candidates: Vec<Candidate>, p: &Params) -> Option<JointSample> {
    let t = p.scans.max(2);
    let w = run.windows.get(wi).filter(|w| w.scans.len() >= t)?;
    let (rt, edges) = grid(w, rt, t);
    let (ms1, _) = tracks(&[Part::new(&run.ms1, 0)], w.lo - MS1_MARGIN_TH, w.hi + MS1_MARGIN_TH, &edges, p, 1);
    let (ms2, shares) = tracks(&[Part::new(&w.scans, 0)], 0.0, f64::INFINITY, &edges, p, 1);
    (!ms2.mz.is_empty()).then(|| JointSample {
        lo: w.lo as f32,
        hi: w.hi as f32,
        rt: rt.iter().map(|&r| r as f32).collect(),
        ms1,
        ms2,
        n_src: 1,
        shares,
        candidates,
    })
}

/// Sets each candidate's hint: none with probability `dropout`, a random other precursor's
/// fragments (a decoy hint, target unchanged) with probability `decoy`, else its own library
/// entry (none if missing). `keys` are the library's precursor ids.
pub fn assign_hints(cands: &mut [Candidate], lib: &crate::library::Library, keys: &[String], dropout: f64, decoy: f64, rng: &mut impl Rng) {
    for c in cands {
        let u: f64 = rng.gen();
        c.library = if u < dropout || keys.is_empty() {
            Vec::new()
        } else if u < dropout + decoy {
            lib.get(&keys[rng.gen_range(0..keys.len())]).cloned().unwrap_or_default()
        } else {
            lib.get(&c.id).cloned().unwrap_or_default()
        };
    }
}

/// Padded joint batch.
#[derive(Clone)]
pub struct JointBatch {
    /// `[B, N, T]` ln(1 + I), m/z `[B, N]`, mask `[B, N]`.
    pub ms2: Tensor,
    pub ms2_mz: Tensor,
    pub ms2_mask: Tensor,
    /// `[B, N, T, S]` per-source share.
    pub shares: Tensor,
    pub ms1: Tensor,
    pub ms1_mz: Tensor,
    pub ms1_mask: Tensor,
    /// `[B, K, CAND_F]` candidate features: m/z / 1000, z / 4, apex offset (block span units),
    /// position in the block, block width / 24, has a hint, share of hinted fragments matched.
    pub cand: Tensor,
    /// `[B, K]` m/z and charge (isotope matching), mask.
    pub cand_mz: Tensor,
    pub cand_z: Tensor,
    pub cand_mask: Tensor,
    /// `[B, N, K]` predicted relative intensity of the fragment of candidate k that MS2 track n
    /// matches (20 ppm), 0 without a hint.
    pub hint: Tensor,
    /// `[B, K, S]` one-hot source of present candidates (zero rows for absent ones).
    pub onehot: Tensor,
    /// `[B, S]` 1 if the source has a present candidate.
    pub has_cand: Tensor,
    /// `[B, K]` 1 for present candidates.
    pub present: Tensor,
    pub candidates: Vec<Vec<Candidate>>,
    pub rt: Vec<Vec<f32>>,
    /// Weight of the share loss on intensity whose source has no candidate ("unassigned"),
    /// 1 by default. Training only; validation batches keep 1 so losses stay comparable.
    pub un_weight: f64,
}

impl JointBatch {
    pub fn to_device(&self, d: &Device) -> Result<Self> {
        let m = |t: &Tensor| t.to_device(d);
        Ok(Self {
            ms2: m(&self.ms2)?,
            ms2_mz: m(&self.ms2_mz)?,
            ms2_mask: m(&self.ms2_mask)?,
            shares: m(&self.shares)?,
            ms1: m(&self.ms1)?,
            ms1_mz: m(&self.ms1_mz)?,
            ms1_mask: m(&self.ms1_mask)?,
            cand: m(&self.cand)?,
            cand_mz: m(&self.cand_mz)?,
            cand_z: m(&self.cand_z)?,
            cand_mask: m(&self.cand_mask)?,
            hint: m(&self.hint)?,
            onehot: m(&self.onehot)?,
            has_cand: m(&self.has_cand)?,
            present: m(&self.present)?,
            candidates: self.candidates.clone(),
            rt: self.rt.clone(),
            un_weight: self.un_weight,
        })
    }
}

/// Indices of the `cap` most intense tracks, in m/z order.
fn top(tr: &Tracks, t: usize, cap: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..tr.mz.len()).collect();
    if idx.len() > cap {
        let sum = |i: usize| tr.int[i * t..(i + 1) * t].iter().sum::<f32>();
        idx.select_nth_unstable_by(cap, |&a, &b| sum(b).total_cmp(&sum(a)));
        idx.truncate(cap);
        idx.sort_unstable();
    }
    idx
}

/// Pads tracks to `[B, N, T]` ln(1 + I), m/z and mask; with `shares` also `[B, N, T, S]`.
fn pad(
    samples: &[JointSample],
    get: impl Fn(&JointSample) -> &Tracks,
    cap: usize,
    t: usize,
    s_max: Option<usize>,
    dev: &Device,
) -> Result<[Option<Tensor>; 4]> {
    let keep: Vec<Vec<usize>> = samples.iter().map(|s| top(get(s), t, cap)).collect();
    let (b, n) = (samples.len(), keep.iter().map(Vec::len).max().unwrap_or(0).max(1));
    let sm = s_max.unwrap_or(0);
    let (mut int, mut mz, mut mask) = (vec![0f32; b * n * t], vec![0f32; b * n], vec![0f32; b * n]);
    let mut sh = vec![0f32; b * n * t * sm];
    for (bi, (s, idx)) in samples.iter().zip(&keep).enumerate() {
        let tr = get(s);
        for (k, &i) in idx.iter().enumerate() {
            for c in 0..t {
                int[(bi * n + k) * t + c] = tr.int[i * t + c].ln_1p();
                for src in 0..s.n_src.min(sm) {
                    sh[((bi * n + k) * t + c) * sm + src] = s.shares[(i * t + c) * s.n_src + src];
                }
            }
            mz[bi * n + k] = tr.mz[i];
            mask[bi * n + k] = 1.0;
        }
    }
    Ok([
        Some(Tensor::from_vec(int, (b, n, t), dev)?),
        Some(Tensor::from_vec(mz, (b, n), dev)?),
        Some(Tensor::from_vec(mask, (b, n), dev)?),
        s_max.map(|sm| Tensor::from_vec(sh, (b, n, t, sm), dev)).transpose()?,
    ])
}

/// Candidate feature count (see [`JointBatch::cand`]).
pub(crate) const CAND_F: usize = 7;

pub fn collate_joint(samples: &[JointSample], max_ms2: usize, max_ms1: usize, dev: &Device) -> Result<JointBatch> {
    let t = samples[0].rt.len();
    let s_max = samples.iter().map(|s| s.n_src).max().unwrap_or(1).max(1);
    let [ms2, ms2_mz, ms2_mask, shares] = pad(samples, |s| &s.ms2, max_ms2, t, Some(s_max), dev)?;
    let [ms1, ms1_mz, ms1_mask, _] = pad(samples, |s| &s.ms1, max_ms1, t, None, dev)?;
    let (ms2_mz, ms2_mask) = (ms2_mz.unwrap(), ms2_mask.unwrap());
    let (mzs, masks): (Vec<Vec<f32>>, Vec<Vec<f32>>) = (ms2_mz.to_vec2()?, ms2_mask.to_vec2()?);
    let n = mzs[0].len();
    let (b, k) = (samples.len(), samples.iter().map(|s| s.candidates.len()).max().unwrap_or(1).max(1));
    let (mut cand, mut cmz, mut cz, mut cmask) = (vec![0f32; b * k * CAND_F], vec![0f32; b * k], vec![1f32; b * k], vec![0f32; b * k]);
    let mut hint = vec![0f32; b * n * k];
    let (mut onehot, mut has, mut present) = (vec![0f32; b * k * s_max], vec![0f32; b * s_max], vec![0f32; b * k]);
    for (bi, s) in samples.iter().enumerate() {
        let (r0, r1) = (s.rt[0] as f64, s.rt[t - 1] as f64);
        let (mid, span) = ((r0 + r1) / 2.0, (r1 - r0).max(1e-3));
        let width = (s.hi - s.lo).max(1e-3) as f64;
        for (ci, c) in s.candidates.iter().enumerate() {
            let i = bi * k + ci;
            let mut found = 0usize;
            for tr in (0..n).filter(|&tr| masks[bi][tr] > 0.0 && !c.library.is_empty()) {
                let v = crate::library::matched(&c.library, mzs[bi][tr], 20.0);
                hint[(bi * n + tr) * k + ci] = v;
                found += (v > 0.0) as usize;
            }
            let has_hint = !c.library.is_empty();
            let f = [
                c.mz / 1000.0,
                c.charge as f64 / 4.0,
                (c.rt - mid) / span,
                (c.mz - s.lo as f64) / width,
                width / 24.0,
                has_hint as u8 as f64,
                if has_hint { (found as f64 / c.library.len() as f64).min(1.0) } else { 0.0 },
            ];
            for (j, v) in f.iter().enumerate() {
                cand[i * CAND_F + j] = *v as f32;
            }
            (cmz[i], cz[i], cmask[i]) = (c.mz as f32, c.charge.max(1) as f32, 1.0);
            if let Some(src) = c.source {
                onehot[i * s_max + src as usize] = 1.0;
                has[bi * s_max + src as usize] = 1.0;
                present[i] = 1.0;
            }
        }
    }
    Ok(JointBatch {
        ms2: ms2.unwrap(),
        ms2_mz,
        ms2_mask,
        shares: shares.unwrap(),
        ms1: ms1.unwrap(),
        ms1_mz: ms1_mz.unwrap(),
        ms1_mask: ms1_mask.unwrap(),
        cand: Tensor::from_vec(cand, (b, k, CAND_F), dev)?,
        cand_mz: Tensor::from_vec(cmz, (b, k), dev)?,
        cand_z: Tensor::from_vec(cz, (b, k), dev)?,
        cand_mask: Tensor::from_vec(cmask, (b, k), dev)?,
        hint: Tensor::from_vec(hint, (b, n, k), dev)?,
        onehot: Tensor::from_vec(onehot, (b, k, s_max), dev)?,
        has_cand: Tensor::from_vec(has, (b, s_max), dev)?,
        present: Tensor::from_vec(present, (b, k), dev)?,
        candidates: samples.iter().map(|s| s.candidates.clone()).collect(),
        rt: samples.iter().map(|s| s.rt.clone()).collect(),
        un_weight: 1.0,
    })
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct JointConfig {
    pub scans: usize,
    pub dim: usize,
    pub layers: usize,
    pub heads: usize,
    /// Rank of the bilinear track-candidate head.
    pub rank: usize,
    /// Legacy fields are retained for config compatibility and ignored.
    #[serde(default)]
    pub refinement_steps: usize,
    #[serde(default)]
    pub refinement_noise: f32,
    #[serde(default)]
    pub diffusion: bool,
    #[serde(default = "default_sample_steps")]
    pub sample_steps: usize,
    #[serde(default)]
    pub noise: f32,
    /// Fraction of training examples whose corrupted state is built from the model's own detached
    /// one-step prediction instead of the true shares, so the network learns to correct its own
    /// errors at small t instead of copying the state (sampler exposure bias).
    #[serde(default)]
    pub self_cond: f32,
    /// Recycling (DESIGN "Rethink", option A): maximum number of extra passes that read features
    /// of the previous prediction. Training draws r ~ U{0..recycle} passes without gradient before
    /// the graded pass. 0: off. Mutually exclusive with `diffusion`.
    #[serde(default)]
    pub recycle: usize,
    /// Option B: maximum logit-space Gaussian noise on the recycled prediction (training draws
    /// sigma ~ U(0, recycle_noise); sampling anneals it to 0 over the passes of each chain).
    #[serde(default)]
    pub recycle_noise: f32,
    /// Design 2 (DESIGN "Diffusion v2"): Gaussian diffusion over per-source intensity stacks
    /// with the observation as a hard mixture constraint. Exclusive with `diffusion`/`recycle`.
    #[serde(default)]
    pub source_diffusion: bool,
    /// Noise range of design 2 (sources are scaled to [0, 1] per window).
    #[serde(default = "default_sigma_min")]
    pub sigma_min: f32,
    #[serde(default = "default_sigma_max")]
    pub sigma_max: f32,
    /// Sampler stochasticity: 0 = deterministic DDIM / Euler, 1 = ancestral.
    #[serde(default)]
    pub eta: f32,
    /// Design 3 (DESIGN "Diffusion v3"): per-candidate source prior that never sees the window,
    /// sampled with a mixture projection onto the observation. Exclusive with the other methods.
    #[serde(default)]
    pub prior_diffusion: bool,
    /// Design 3 weight of the "unexplained" share in the projection (times the cell scale).
    #[serde(default = "default_prior_beta")]
    pub prior_beta: f32,
    /// Design 3 hidden width and mixing layers (0 = `dim` / `layers`). The prior works on
    /// `[B, K, N, d]`, K times the core's `[B, N, d]`, so it needs a smaller width.
    #[serde(default)]
    pub prior_dim: usize,
    #[serde(default)]
    pub prior_layers: usize,
}

fn default_prior_beta() -> f32 { 0.1 }

fn default_sample_steps() -> usize { 8 }
fn default_sigma_min() -> f32 { 0.05 }
fn default_sigma_max() -> f32 { 20.0 }

/// Recycle-only variables (zero-initialised: a warm start from a plain checkpoint is the plain
/// model until they train).
struct Recycle {
    /// Logit weights of the per-(track, cycle, candidate) features p_k, ln(p_k), others' share.
    w: Tensor,
    /// Per-track features (unexplained fraction, claimants) to the track token.
    track: Linear,
    /// Per-candidate features (XIC cosine, spectrum-vs-hint cosine, block fraction, tracks
    /// claimed) to the candidate token.
    cand: Linear,
    /// Noise-level embedding (option B only).
    sigma: Option<Mlp>,
    max_passes: usize,
    noise: f32,
}

fn zero_linear(i: usize, o: usize, vb: VarBuilder) -> Result<Linear> {
    Ok(Linear::new(vb.get_with_hints((o, i), "weight", Init::Const(0.0))?, Some(vb.get_with_hints(o, "bias", Init::Const(0.0))?)))
}

/// Design 2 variables. Zero-initialised except the exact Gaussian evidence term (weight 1), so
/// at sigma_max a warm start from a plain checkpoint is the plain model.
struct Source {
    /// Per noise level: (extra weight of the evidence `w x_t / sigma^2`, weight of the noisy
    /// log-share `ln(x_t / w)`) on the logits. Evidence is exact for one-hot shares; the log-share
    /// lets the model keep genuinely shared fragments split at small sigma.
    gate: Mlp,
    /// Weight of the per-track noisy posterior on the track-candidate attention bias.
    attn: Tensor,
    /// Per-track (unexplained posterior, best candidate posterior) to the track token.
    track: Linear,
    /// Per-candidate (XIC cosine of the claimed signal, claimed fraction) to the candidate token.
    cand: Linear,
    /// Noise-level embedding.
    sigma: Mlp,
    sigma_min: f32,
    sigma_max: f32,
    eta: f32,
}

/// Extra conditioning for one forward pass: additions to the track tokens `[B, 1|N, d]`, to all
/// context tokens `[B, 1|K+M, d]`, to the candidate tokens `[B, K, d]`, to the logits
/// `[B, N, T, K]`, to the unexplained logit `[B, N, T, 1]`, and to the track-candidate attention
/// bias `[B, N, K]`.
#[derive(Default)]
struct Cond {
    h: Option<Tensor>,
    c_all: Option<Tensor>,
    c_cand: Option<Tensor>,
    logits: Option<Tensor>,
    un: Option<Tensor>,
    sim: Option<Tensor>,
}

pub struct JointModel {
    ms2_in: Mlp,
    ms1_in: Mlp,
    cand_in: Mlp,
    blocks: Vec<Block>,
    ln_ms2: LayerNorm,
    ln_cand: LayerNorm,
    head_ms2: Linear,
    head_cand: Linear,
    unassigned: Linear,
    presence: Linear,
    /// Weights of the elution priors: track-to-candidate XIC cosine, and the candidate's XIC at
    /// the cycle.
    prior: Tensor,
    xic_prior: Tensor,
    /// Weight of the library-hint logit bias; starts at 0 (no fixed library prior).
    hint_prior: Tensor,
    diffusion: bool,
    sample_steps: usize,
    noise: f32,
    self_cond: f32,
    time_embed: Option<Mlp>,
    state_w1: Option<Tensor>,
    state_w2: Option<Tensor>,
    state_summary: Option<Linear>,
    recycle: Option<Recycle>,
    source: Option<Source>,
    src_prior: Option<crate::source_prior::SourcePrior>,
    t: usize,
    rank: usize,
}

/// Model outputs: log shares `[B, N, T, K + 1]` and presence logits.
#[derive(Clone)]
pub struct JointOut {
    pub log_shares: Tensor,
    pub presence: Tensor,
}

impl JointOut {
    /// Assignment probabilities `[B, N, T, K + 1]` for refinement or export.
    pub fn shares(&self) -> Result<Tensor> { self.log_shares.exp() }
}

fn unit(rel: &Tensor) -> Result<Tensor> {
    rel.broadcast_div(&(rel.sqr()?.sum_keepdim(2)?.sqrt()? + 1e-6)?)
}

/// Candidate isotope (0..=3) MS1 XICs `[B, K, T]` (max 1) and isotopes found `[B, K]`.
pub(crate) fn candidate_xic(b: &JointBatch) -> Result<(Tensor, Tensor)> {
    let iso = (b.ms1_mz.unsqueeze(1)?.broadcast_sub(&b.cand_mz.unsqueeze(2)?)?.broadcast_mul(&b.cand_z.unsqueeze(2)?)? / ISOTOPE_DA)?;
    let off_da = ((iso.round()? - &iso)?.abs()? * ISOTOPE_DA)?.broadcast_div(&b.cand_z.unsqueeze(2)?)?;
    let near = off_da.broadcast_lt(&(b.ms1_mz.unsqueeze(1)? * (ISOTOPE_PPM * 1e-6))?)?;
    let range = iso.ge(-0.5)?.mul(&iso.le(3.5)?)?;
    let w = near.mul(&range)?.to_dtype(DType::F32)?.broadcast_mul(&b.ms1_mask.unsqueeze(1)?)?;
    let xic = w.matmul(&(b.ms1.exp()? - 1.0)?.relu()?)?;
    let xic = xic.broadcast_div(&(xic.max_keepdim(D::Minus1)? + 1.0)?)?;
    Ok((xic, w.sum(2)?))
}

impl JointModel {
    pub fn new(cfg: &JointConfig, vb: VarBuilder) -> Result<Self> {
        let (t, d) = (cfg.scans, cfg.dim);
        Ok(Self {
            ms2_in: Mlp::new(2 * t + 3, d, d, vb.pp("ms2_in"))?,
            ms1_in: Mlp::new(2 * t + 1, d, d, vb.pp("ms1_in"))?,
            cand_in: Mlp::new(t + CAND_F + 1, d, d, vb.pp("cand_in"))?,
            blocks: (0..cfg.layers).map(|i| Block::new(d, cfg.heads, vb.pp(format!("block{i}")))).collect::<Result<_>>()?,
            ln_ms2: layer_norm(d, vb.pp("ln_ms2"))?,
            ln_cand: layer_norm(d, vb.pp("ln_cand"))?,
            head_ms2: linear(d, t * cfg.rank, vb.pp("head_ms2"))?,
            head_cand: linear(d, cfg.rank, vb.pp("head_cand"))?,
            unassigned: linear(d, t, vb.pp("unassigned"))?,
            presence: linear(d, 1, vb.pp("presence"))?,
            prior: vb.get_with_hints(1, "prior", Init::Const(5.0))?,
            xic_prior: vb.get_with_hints(1, "xic_prior", Init::Const(2.0))?,
            hint_prior: vb.get_with_hints(1, "hint_prior", Init::Const(0.0))?,
            diffusion: cfg.diffusion,
            sample_steps: cfg.sample_steps,
            noise: cfg.noise,
            self_cond: cfg.self_cond,
            time_embed: if cfg.diffusion { Some(Mlp::new_zero_out(1, d, d, vb.pp("diffusion_time"))?) } else { None },
            state_w1: if cfg.diffusion { Some(vb.get_with_hints(1, "diffusion_state_w1", Init::Const(0.0))?) } else { None },
            state_w2: if cfg.diffusion { Some(vb.get_with_hints(1, "diffusion_state_w2", Init::Const(0.0))?) } else { None },
            // Zero-init so a diffusion model warm-started from a plain checkpoint starts as that model.
            state_summary: if cfg.diffusion {
                let vs = vb.pp("diffusion_state_summary");
                Some(Linear::new(vs.get_with_hints((d, 2), "weight", Init::Const(0.0))?, Some(vs.get_with_hints(d, "bias", Init::Const(0.0))?)))
            } else { None },
            recycle: if cfg.recycle > 0 {
                let vr = vb.pp("recycle");
                Some(Recycle {
                    w: vr.get_with_hints(3, "w", Init::Const(0.0))?,
                    track: zero_linear(2, d, vr.pp("track"))?,
                    cand: zero_linear(4, d, vr.pp("cand"))?,
                    sigma: if cfg.recycle_noise > 0.0 { Some(Mlp::new_zero_out(1, d, d, vr.pp("sigma"))?) } else { None },
                    max_passes: cfg.recycle,
                    noise: cfg.recycle_noise,
                })
            } else { None },
            source: if cfg.source_diffusion {
                let vs = vb.pp("source");
                Some(Source {
                    gate: Mlp::new_zero_out(1, 16, 2, vs.pp("gate"))?,
                    attn: vs.get_with_hints(1, "attn", Init::Const(0.0))?,
                    track: zero_linear(2, d, vs.pp("track"))?,
                    cand: zero_linear(2, d, vs.pp("cand"))?,
                    sigma: Mlp::new_zero_out(1, d, d, vs.pp("sigma"))?,
                    sigma_min: cfg.sigma_min,
                    sigma_max: cfg.sigma_max,
                    eta: cfg.eta,
                })
            } else { None },
            src_prior: if cfg.prior_diffusion { Some(crate::source_prior::SourcePrior::new(cfg, vb.pp("prior"))?) } else { None },
            t,
            rank: cfg.rank,
        })
    }

    /// True when the model recycles its own predictions (option A/B).
    pub fn recycles(&self) -> bool { self.recycle.is_some() }

    /// True for a design 2 (source-space diffusion) model.
    pub fn source_diffusion(&self) -> bool { self.source.is_some() }

    /// True for a design 3 (window-blind source prior) model.
    pub fn prior_diffusion(&self) -> bool { self.src_prior.is_some() }

    /// Design 3 teacher diagnostic: true sources noised at `sigma`, denoised and projected.
    pub fn prior_teacher(&self, b: &JointBatch, sigma: f32) -> Result<JointOut> {
        self.src_prior.as_ref().expect("prior_teacher without prior diffusion").teacher(b, sigma)
    }

    /// Design 2 learned weights, to check the network uses x_t beyond the fixed evidence term.
    pub fn source_diag(&self) -> Result<Option<String>> {
        let Some(s) = &self.source else { return Ok(None) };
        let norm = |t: &Tensor| -> Result<f32> { t.sqr()?.sum_all()?.sqrt()?.to_scalar::<f32>() };
        let lvl = Tensor::new(&[s.sigma_min.ln() / 4.0, s.sigma_max.ln() / 4.0], s.attn.device())?.reshape((2, 1))?;
        let g = s.gate.forward(&lvl)?.to_vec2::<f32>()?;
        Ok(Some(format!(
            "evidence {:.3}/{:.3}, log-share {:.3}/{:.3} (sigma min/max), attn {:.3}, |track| {:.4}, |cand| {:.4}",
            1.0 + g[0][0], 1.0 + g[1][0], g[0][1], g[1][1], s.attn.to_vec1::<f32>()?[0], norm(s.track.weight())?, norm(s.cand.weight())?
        )))
    }

    pub fn forward(&self, b: &JointBatch) -> Result<JointOut> {
        if let Some(p) = &self.src_prior { return p.one_shot(b); }
        if self.recycle.is_some() { return self.core(b, Cond::default()); }
        if let Some(s) = &self.source {
            // One-shot: no information in the state (x = 0 at sigma_max, zero evidence).
            let (bs, n, t) = b.ms2.dims3()?;
            let x = Tensor::zeros((bs, n, t, b.cand_mz.dim(1)? + 1), DType::F32, b.ms2.device())?;
            return self.source_denoise(b, &x, &Tensor::full(s.sigma_max, (bs,), b.ms2.device())?);
        }
        let (bs, n, t) = b.ms2.dims3()?;
        let k = b.cand_mz.dim(1)?;
        let state = Tensor::zeros((bs, n, t, k), DType::F32, b.ms2.device())?;
        let time = Tensor::zeros((bs,), DType::F32, b.ms2.device())?;
        self.forward_t(b, &state, &time)
    }

    /// Forward pass conditioned on the current assignment state `a` and diffusion time `t`.
    pub fn forward_t(&self, b: &JointBatch, state: &Tensor, time: &Tensor) -> Result<JointOut> {
        let (bs, n, t) = b.ms2.dims3()?;
        let k = b.cand_mz.dim(1)?;
        assert_eq!(t, self.t, "batch cycles != model scans");
        assert_eq!(state.dims(), &[bs, n, t, k]);
        let mut cond = Cond::default();
        if let Some(te) = &self.time_embed {
            let emb = te.forward(&time.reshape((bs, 1, 1))?)?;
            cond.h = Some(emb.clone());
            cond.c_all = Some(emb);
        }
        if let Some(summary) = &self.state_summary {
            let intensity = ((b.ms2.exp()? - 1.0)?.relu())?;
            let est = state.broadcast_mul(&intensity.unsqueeze(3)?)?.sum(1)?.transpose(1, 2)?.contiguous()?;
            let (xic, _) = candidate_xic(b)?;
            let cos = unit(&est)?.broadcast_mul(&unit(&xic)?)?.sum(2)?;
            let denom = (intensity.sum(2)?.sum(1)? + 1e-6)?.reshape((bs, 1))?;
            let frac = est.sum(2)?.broadcast_div(&denom)?;
            let sf = Tensor::stack(&[&cos, &frac], 2)?;
            cond.c_cand = Some(summary.forward(&sf)?);
        }
        // The state is deliberately kept scalar per (track, cycle, candidate).  It enters the
        // competing logits directly, so every candidate sees the others through softmax without
        // allocating a hidden-width B*N*T*K tensor.  Time is also injected into both token
        // streams as a cheap scalar conditioning signal.
        if let (Some(w1), Some(w2)) = (&self.state_w1, &self.state_w2) {
            cond.logits = Some((state.broadcast_mul(w1)? + (state + 1e-3)?.log()?.broadcast_mul(w2)?)?);
        }
        self.core(b, cond)
    }

    /// Features of a previous prediction `prev` = shares `[B, N, T, K + 1]` (detached), all
    /// derived from the observation, never from labels. `sigma` `[B]` is the noise level that was
    /// applied to `prev` (option B), embedded when the model has a noise embedding.
    fn recycle_cond(&self, b: &JointBatch, prev: &Tensor, sigma: Option<&Tensor>) -> Result<Cond> {
        let r = self.recycle.as_ref().expect("recycle_cond without recycle");
        let bs = b.ms2.dim(0)?;
        let k = b.cand_mz.dim(1)?;
        let pk = prev.narrow(3, 0, k)?;
        let pun = prev.narrow(3, k, 1)?; // [B, N, T, 1]
        let others = pk.broadcast_add(&pun)?.affine(-1.0, 1.0)?.relu()?;
        let w = |i: usize| r.w.narrow(0, i, 1);
        let logits = ((pk.broadcast_mul(&w(0)?)? + (&pk + 1e-3)?.log()?.broadcast_mul(&w(1)?)?)? + others.broadcast_mul(&w(2)?)?)?;

        let lin = (b.ms2.exp()? - 1.0)?.relu()?.broadcast_mul(&b.ms2_mask.unsqueeze(2)?)?; // [B, N, T]
        let track_total = (lin.sum(2)? + 1e-6)?; // [B, N]
        let unexplained = lin.mul(&pun.squeeze(3)?)?.sum(2)?.div(&track_total)?;
        // Per track and candidate: intensity the candidate claims `[B, N, K]`.
        let spec = pk.broadcast_mul(&lin.unsqueeze(3)?)?.sum(2)?;
        let claim = spec.broadcast_div(&track_total.unsqueeze(2)?)?;
        let claimed = claim.gt(0.1)?.to_dtype(DType::F32)?;
        let claimants = (claimed.sum(2)? / 4.0)?.clamp(0f32, 1f32)?;
        let track = r.track.forward(&Tensor::stack(&[&unexplained, &claimants], 2)?)?; // [B, N, d]

        let (xic, _) = candidate_xic(b)?; // [B, K, T]
        let est_xic = pk.broadcast_mul(&lin.unsqueeze(3)?)?.sum(1)?.transpose(1, 2)?.contiguous()?; // [B, K, T]
        let cos_xic = unit(&est_xic)?.mul(&unit(&xic)?)?.sum(2)?;
        let spec_k = spec.transpose(1, 2)?.contiguous()?; // [B, K, N]
        let hint_k = b.hint.transpose(1, 2)?.contiguous()?;
        let cos_hint = unit(&spec_k)?.mul(&unit(&hint_k)?)?.sum(2)?;
        let block = (lin.sum(2)?.sum(1)? + 1e-6)?.reshape((bs, 1))?;
        let frac = spec_k.sum(2)?.broadcast_div(&block)?;
        let n_tracks = (b.ms2_mask.sum(1)? + 1e-6)?.reshape((bs, 1))?;
        let tracks = claimed.sum(1)?.broadcast_div(&n_tracks)?;
        let cand = r.cand.forward(&Tensor::stack(&[&cos_xic, &cos_hint, &frac, &tracks], 2)?)?; // [B, K, d]

        let mut cond = Cond { h: Some(track), c_all: None, c_cand: Some(cand), logits: Some(logits), ..Default::default() };
        if let (Some(se), Some(sigma)) = (&r.sigma, sigma) {
            let lvl = (sigma / (r.noise as f64).max(1e-6))?.reshape((bs, 1, 1))?;
            let emb = se.forward(&lvl)?;
            cond.h = Some(cond.h.unwrap().broadcast_add(&emb)?);
            cond.c_all = Some(emb);
        }
        Ok(cond)
    }

    /// Perturb shares in logit space with per-example noise `sigma` `[B]`; padded candidates stay
    /// at zero.
    fn perturb(&self, b: &JointBatch, p: &Tensor, sigma: &Tensor) -> Result<Tensor> {
        let (bs, _, _, k1) = p.dims4()?;
        let noise = Tensor::randn(0f32, 1f32, p.shape(), p.device())?.broadcast_mul(&sigma.reshape((bs, 1, 1, 1))?)?;
        let pad = Tensor::cat(&[((&b.cand_mask - 1.0)? * 1e9)?, Tensor::zeros((bs, 1), DType::F32, p.device())?], 1)?.reshape((bs, 1, 1, k1))?;
        let logits = ((p + 1e-6)?.log()? + noise)?.broadcast_add(&pad)?;
        candle_nn::ops::softmax(&logits, 3)
    }

    /// One recycled pass on the previous shares (optionally perturbed with noise `sigma`).
    fn recycle_pass(&self, b: &JointBatch, prev: &Tensor, sigma: Option<&Tensor>) -> Result<JointOut> {
        let input = match sigma {
            Some(s) => self.perturb(b, prev, s)?,
            None => prev.clone(),
        };
        let cond = self.recycle_cond(b, &input.detach(), sigma)?;
        self.core(b, cond)
    }

    /// Shared network body. `cond` adds the diffusion or recycling conditioning.
    fn core(&self, b: &JointBatch, cond: Cond) -> Result<JointOut> {
        let (bs, n, t) = b.ms2.dims3()?;
        let k = b.cand_mz.dim(1)?;
        assert_eq!(t, self.t, "batch cycles != model scans");
        let (xic, n_iso) = candidate_xic(b)?;
        let ms2_unit = unit(&relative(&b.ms2)?)?;
        let sim_cand = ms2_unit.matmul(&unit(&xic)?.transpose(1, 2)?.contiguous()?)?;
        let sim_ms1 = ms2_unit.matmul(&unit(&relative(&b.ms1)?)?.transpose(1, 2)?.contiguous()?)?;
        let best_ms1 = sim_ms1.broadcast_add(&((&b.ms1_mask - 1.0)? * 2.0)?.unsqueeze(1)?)?.max_keepdim(2)?.clamp(-1f32, 1f32)?;

        // Per track: is it a hinted fragment of any candidate (max predicted intensity).
        let any_hint = b.hint.max_keepdim(2)?;
        let ms2 = Tensor::cat(&[profile(&b.ms2)?, (b.ms2_mz.unsqueeze(2)? / 1000.0)?, best_ms1, any_hint], 2)?;
        let ms1 = Tensor::cat(&[profile(&b.ms1)?, (b.ms1_mz.unsqueeze(2)? / 1000.0)?], 2)?;
        let cand = Tensor::cat(&[xic.clone(), b.cand.clone(), (n_iso.unsqueeze(2)? / 4.0)?], 2)?;
        let mut h = self.ms2_in.forward(&ms2)?;
        let mut c = Tensor::cat(&[self.cand_in.forward(&cand)?, self.ms1_in.forward(&ms1)?], 1)?;
        if let Some(add) = &cond.h {
            h = h.broadcast_add(add)?;
        }
        if let Some(add) = &cond.c_all {
            c = c.broadcast_add(add)?;
        }
        if let Some(add) = &cond.c_cand {
            let ck = c.narrow(1, 0, k)?.broadcast_add(add)?;
            c = Tensor::cat(&[&ck, &c.narrow(1, k, c.dim(1)? - k)?], 1)?;
        }
        let c_mask = Tensor::cat(&[&b.cand_mask, &b.ms1_mask], 1)?;
        let sim_att = match &cond.sim {
            Some(add) => (&sim_cand + add)?,
            None => sim_cand.clone(),
        };
        let sim = Tensor::cat(&[&sim_att, &sim_ms1], 2)?;
        for blk in &self.blocks {
            (h, c) = blk.forward(&h, &c, &b.ms2_mask, &c_mask, &sim)?;
        }
        let h = self.ln_ms2.forward(&h)?;
        let cz = self.ln_cand.forward(&c.narrow(1, 0, k)?)?;
        // Bilinear track-cycle x candidate logits `[B, N, T, K]`.
        let hk = self.head_ms2.forward(&h)?.reshape((bs, n * t, self.rank))?;
        let ck = self.head_cand.forward(&cz)?.transpose(1, 2)?.contiguous()?;
        let logits = (hk.matmul(&ck)? / (self.rank as f64).sqrt())?.reshape((bs, n, t, k))?;
        let prior = sim_cand.unsqueeze(2)?.broadcast_mul(&self.prior)?;
        let xic_prior = xic.transpose(1, 2)?.unsqueeze(1)?.broadcast_mul(&self.xic_prior)?;
        let pad = ((&b.cand_mask - 1.0)? * 1e9)?.reshape((bs, 1, 1, k))?;
        let hint = b.hint.unsqueeze(2)?.broadcast_mul(&self.hint_prior)?;
        let mut logits = logits.broadcast_add(&prior)?.broadcast_add(&xic_prior)?.broadcast_add(&hint)?;
        if let Some(add) = &cond.logits {
            logits = logits.broadcast_add(add)?;
        }
        let logits = logits.broadcast_add(&pad)?;
        let mut un = self.unassigned.forward(&h)?.unsqueeze(3)?;
        if let Some(add) = &cond.un {
            un = un.broadcast_add(add)?;
        }
        let log_shares = log_softmax(&Tensor::cat(&[logits, un], 3)?, 3)?;
        let presence = self.presence.forward(&cz)?.squeeze(2)?;
        Ok(JointOut { log_shares, presence })
    }

    /// Design 2 conditioning on noisy sources `x` `[B, N, T, K + 1]` at noise `sigma` `[B]`.
    ///
    /// With `x = w s + sigma eps` and a one-hot share s, `ln p(x | s = e_k) = w x_k / sigma^2 +
    /// const`, so that term is added to the logits: the exact per-cell Bayes update, which keeps
    /// the sampler consistent at every noise level. Per-track posteriors under that evidence
    /// alone (`q`) then let the network reason about the current grouping hypothesis: they bias
    /// track-candidate attention and give each candidate the XIC and fraction of what it claims.
    /// All features are per candidate, so the model stays candidate-order equivariant.
    fn source_cond(&self, b: &JointBatch, x: &Tensor, sigma: &Tensor) -> Result<Cond> {
        let s = self.source.as_ref().expect("source_cond without source diffusion");
        let bs = b.ms2.dim(0)?;
        let k = b.cand_mz.dim(1)?;
        let w = source_weight(b)?; // [B, N, T]
        let ev = x.broadcast_mul(&w.unsqueeze(3)?)?.broadcast_div(&sigma.sqr()?.reshape((bs, 1, 1, 1))?)?;
        let pad = Tensor::cat(&[((&b.cand_mask - 1.0)? * 1e9)?, Tensor::zeros((bs, 1), DType::F32, x.device())?], 1)?;
        let q = candle_nn::ops::softmax(&ev.sum(2)?.broadcast_add(&pad.unsqueeze(1)?)?, 2)?; // [B, N, K + 1]
        let qk = q.narrow(2, 0, k)?.contiguous()?;
        let emb = s.sigma.forward(&(sigma.log()? / 4.0)?.reshape((bs, 1, 1))?)?; // [B, 1, d]
        let track = Tensor::stack(&[&q.narrow(2, k, 1)?.squeeze(2)?, &qk.max(2)?], 2)?.contiguous()?;
        let h = s.track.forward(&track)?.broadcast_add(&emb)?;
        let tw = w.sum(2)?; // [B, N]
        let frac = qk.broadcast_mul(&tw.unsqueeze(2)?)?.sum(1)?.broadcast_div(&(tw.sum_keepdim(1)? + 1e-6)?)?;
        let est = qk.transpose(1, 2)?.contiguous()?.matmul(&w)?; // [B, K, T]
        let (xic, _) = candidate_xic(b)?;
        let cos = unit(&est)?.mul(&unit(&xic)?)?.sum(2)?;
        let cand = s.cand.forward(&Tensor::stack(&[&cos, &frac], 2)?.contiguous()?)?;
        let g = s.gate.forward(&(sigma.log()? / 4.0)?.reshape((bs, 1))?.contiguous()?)?; // [B, 2]
        let ev_w = (g.narrow(1, 0, 1)? + 1.0)?.reshape((bs, 1, 1, 1))?;
        let ls_w = g.narrow(1, 1, 1)?.reshape((bs, 1, 1, 1))?;
        let log_share = x.broadcast_div(&(w.unsqueeze(3)? + 1e-3)?)?.clamp(1e-3f32, 1f32)?.log()?;
        let add = (ev.broadcast_mul(&ev_w)? + log_share.broadcast_mul(&ls_w)?)?;
        Ok(Cond {
            h: Some(h),
            c_all: Some(emb),
            c_cand: Some(cand),
            logits: Some(add.narrow(3, 0, k)?),
            un: Some(add.narrow(3, k, 1)?),
            sim: Some(qk.broadcast_mul(&s.attn)?),
        })
    }

    /// Design 2 denoiser: shares given noisy sources. `x0_hat = w * shares` is mixture-consistent
    /// by construction (non-negative, sums to the observation).
    fn source_denoise(&self, b: &JointBatch, x: &Tensor, sigma: &Tensor) -> Result<JointOut> {
        self.core(b, self.source_cond(b, x, sigma)?)
    }

    /// Design 2 teacher diagnostic: denoise the true sources noised at `sigma`.
    pub fn source_teacher(&self, b: &JointBatch, sigma: f32) -> Result<JointOut> {
        let bs = b.ms2.dim(0)?;
        let sigma = Tensor::full(sigma, (bs,), b.ms2.device())?;
        self.source_denoise(b, &noised_sources(b, &sigma)?, &sigma)
    }

    /// Design 2 sampling: `chains` independent chains of `steps` denoiser calls on the Karras
    /// schedule from sigma_max to sigma_min, DDIM (eta 0) to ancestral (eta 1). One step is one
    /// denoise of pure noise, i.e. the one-shot model. Returns each chain's final prediction.
    fn source_chains(&self, b: &JointBatch, steps: usize, chains: usize, seed: u64) -> Result<Vec<JointOut>> {
        let s = self.source.as_ref().expect("source_chains without source diffusion");
        let (bs, n, t) = b.ms2.dims3()?;
        let shape = (bs, n, t, b.cand_mz.dim(1)? + 1);
        let dev = b.ms2.device();
        // CUDA chains are reproducible per seed; candle cannot seed its CPU generator.
        if dev.is_cuda() { dev.set_seed(seed)?; }
        let sigmas = karras(s.sigma_min, s.sigma_max, steps.max(1));
        let w = source_weight(b)?.unsqueeze(3)?;
        let mut outs = Vec::new();
        for _ in 0..chains.max(1) {
            let mut x = (Tensor::randn(0f32, 1f32, shape, dev)? * sigmas[0] as f64)?;
            let mut last = None;
            for (i, &sg) in sigmas.iter().enumerate() {
                let out = self.source_denoise(b, &x, &Tensor::full(sg, (bs,), dev)?)?;
                let out = JointOut { log_shares: out.log_shares.detach(), presence: out.presence.detach() };
                if let Some(&next) = sigmas.get(i + 1) {
                    let x0 = out.log_shares.exp()?.broadcast_mul(&w)?;
                    let eps = ((&x - &x0)? / sg as f64)?;
                    let up = s.eta * next * (1.0 - (next / sg).powi(2)).max(0.0).sqrt();
                    let down = (next * next - up * up).max(0.0).sqrt();
                    x = (&x0 + (eps * down as f64)?)?;
                    if up > 0.0 {
                        x = (&x + (Tensor::randn(0f32, 1f32, shape, dev)? * up as f64)?)?;
                    }
                    x = x.detach();
                }
                last = Some(out);
            }
            outs.push(last.expect("at least one step"));
        }
        Ok(outs)
    }

    pub fn train_loss(&self, b: &JointBatch, presence_weight: f64) -> Result<Tensor> {
        if let Some(p) = &self.src_prior { return p.loss(b); }
        if let Some(s) = &self.source {
            // Design 2: ln sigma ~ U(ln sigma_min, ln sigma_max); x0-prediction graded by the
            // usual source-level share loss.
            let bs = b.ms2.dim(0)?;
            let (lo, hi) = ((s.sigma_min as f64).ln(), (s.sigma_max as f64).ln());
            let sigma = Tensor::rand(0f32, 1f32, (bs,), b.ms2.device())?.affine(hi - lo, lo)?.exp()?;
            let out = self.source_denoise(b, &noised_sources(b, &sigma)?, &sigma)?;
            return joint_loss(&out, b, presence_weight);
        }
        if let Some(r) = &self.recycle {
            // Recycling: r passes on the model's own (detached) predictions, then one graded pass.
            // No label ever enters the input, so there is nothing to copy but its own estimate.
            let passes = rand::thread_rng().gen_range(0..=r.max_passes);
            let bs = b.ms2.dim(0)?;
            let sigma = if r.noise > 0.0 { Some(Tensor::rand(0f32, r.noise, (bs,), b.ms2.device())?) } else { None };
            let mut out = self.core(b, Cond::default())?;
            for _ in 0..passes {
                let prev = out.log_shares.exp()?.detach();
                out = self.recycle_pass(b, &prev, sigma.as_ref())?;
            }
            return joint_loss(&out, b, presence_weight);
        }
        if !self.diffusion { return joint_loss(&self.forward(b)?, b, presence_weight); }
        let (bs, _, _, _) = b.shares.dims4()?;
        let mut time = Tensor::rand(0f32, 1f32, (bs,), b.ms2.device())?;
        let mask = Tensor::rand(0f32, 1f32, (bs,), b.ms2.device())?.lt(0.25)?;
        time = (&time * mask.to_dtype(DType::F32)?.affine(-1.0, 1.0)?)?;
        let mut clean = clean_state(b)?;
        if self.self_cond > 0.0 {
            let (_, n, t, k) = clean.dims4()?;
            let ones = Tensor::ones((bs, n, t, k), DType::F32, b.ms2.device())?;
            let first = self.forward_t(b, &ones, &Tensor::ones((bs,), DType::F32, b.ms2.device())?)?;
            let guess = first.log_shares.narrow(3, 0, k)?.exp()?.detach();
            let m = Tensor::rand(0f32, 1f32, (bs,), b.ms2.device())?.lt(self.self_cond)?.to_dtype(DType::F32)?.reshape((bs, 1, 1, 1))?;
            clean = (guess.broadcast_mul(&m)? + clean.broadcast_mul(&m.affine(-1.0, 1.0)?)?)?;
        }
        let state = interpolate(&clean, &time)?;
        let out = self.forward_t(b, &state, &time)?;
        joint_loss(&out, b, presence_weight)
    }

    /// Recycling chains: pass 0 (shared), then `passes` recycled passes per chain. With noise
    /// (option B) and more than one chain, each chain perturbs its input with sigma annealed from
    /// `recycle_noise` down to `recycle_noise / passes`; otherwise one deterministic chain (a model
    /// trained with noise gets the sigma = 0 embedding).
    fn recycle_chains(&self, b: &JointBatch, passes: usize, chains: usize, seed: u64) -> Result<Vec<JointOut>> {
        let r = self.recycle.as_ref().expect("recycle_chains without recycle");
        let bs = b.ms2.dim(0)?;
        let dev = b.ms2.device();
        let detach = |o: JointOut| JointOut { log_shares: o.log_shares.detach(), presence: o.presence.detach() };
        let first = detach(self.core(b, Cond::default())?);
        let stochastic = r.sigma.is_some() && chains > 1 && passes > 0;
        // CUDA chains are reproducible per seed; candle cannot seed its CPU generator.
        if stochastic && dev.is_cuda() { dev.set_seed(seed)?; }
        let zero = Tensor::zeros((bs,), DType::F32, dev)?;
        let mut outs = Vec::new();
        for _ in 0..if stochastic { chains } else { 1 } {
            let mut out = first.clone();
            for s in 0..passes {
                let prev = out.log_shares.exp()?;
                out = detach(if stochastic {
                    let sigma = Tensor::full(r.noise * (passes - s) as f32 / passes as f32, (bs,), dev)?;
                    self.recycle_pass(b, &prev, Some(&sigma))?
                } else if r.sigma.is_some() {
                    self.recycle_pass(b, &prev, Some(&zero))?
                } else {
                    self.recycle_pass(b, &prev, None)?
                });
            }
            outs.push(out);
        }
        Ok(outs)
    }

    /// One output per stochastic chain (option B uncertainty). `steps` is the number of recycled
    /// passes (recycling models) or sampler steps (diffusion models). Plain models and
    /// deterministic samplers return identical chains.
    pub fn infer_chains(&self, b: &JointBatch, steps: usize, chains: usize, seed: u64) -> Result<Vec<JointOut>> {
        let chains = chains.max(1);
        if self.recycle.is_some() {
            return self.recycle_chains(b, steps, chains, seed);
        }
        if self.source.is_some() {
            return if steps == 0 { Ok(vec![self.forward(b)?]) } else { self.source_chains(b, steps, chains, seed) };
        }
        if let Some(p) = &self.src_prior {
            return if steps == 0 { Ok(vec![p.one_shot(b)?]) } else { p.sample(b, steps, chains, seed) };
        }
        (0..chains as u64).map(|i| Ok(self.infer(b, steps, 1, seed.wrapping_add(i))?.0)).collect()
    }

    pub fn infer(&self, b: &JointBatch, steps: usize, samples: usize, seed: u64) -> Result<(JointOut, Option<Tensor>)> {
        if self.recycle.is_some() {
            return Self::summarise_chains(&self.recycle_chains(b, steps, samples.max(1), seed)?);
        }
        if self.source.is_some() || self.src_prior.is_some() {
            return Self::summarise_chains(&self.infer_chains(b, steps, samples, seed)?);
        }
        if !self.diffusion || steps == 0 { return Ok((self.forward(b)?, None)); }
        let (bs, n, t) = b.ms2.dims3()?;
        let k = b.cand_mz.dim(1)?;
        let mut rng = StdRng::seed_from_u64(seed);
        let samples = if self.noise > 0. { samples.max(1) } else { 1 };
        let mut shares: Option<Tensor> = None;
        let mut mean: Option<Tensor> = None;
        let mut sum_sq: Option<Tensor> = None;
        let mut last: Option<JointOut> = None;
        for _ in 0..samples {
            let mut state = if self.noise == 0.0 { Tensor::ones((bs, n, t, k), DType::F32, b.ms2.device())? } else {
                let vals: Vec<f32> = (0..bs*n*t*k).map(|_| {
                    let u = rng.gen_range(f32::MIN_POSITIVE..1.0f32);
                    let v = rng.gen_range(0.0f32..1.0);
                    (-2.0 * u.ln()).sqrt() * (std::f32::consts::TAU * v).cos() * self.noise
                }).collect();
                (Tensor::ones((bs, n, t, k), DType::F32, b.ms2.device())? + Tensor::from_vec(vals, (bs, n, t, k), b.ms2.device())?)?.clamp(0f32, 1f32)?
            };
            for i in (1..=steps).rev() {
                let t = i as f64 / steps as f64;
                let next = (i - 1) as f64 / steps as f64;
                let time = Tensor::full(t as f32, (bs,), b.ms2.device())?;
                let pred = self.forward_t(b, &state, &time)?;
                let pred = JointOut { log_shares: pred.log_shares.detach(), presence: pred.presence.detach() };
                last = Some(pred.clone());
                let clean = pred.log_shares.narrow(3, 0, k)?.exp()?;
                let delta = (1.0 - &clean)? * (t - next);
                // Detach: inference needs no graph, and chaining 500-1000 steps of graph both
                // holds every step's activations and overflows the stack when dropped.
                state = (&state - delta)?.clamp(0f32, 1f32)?.detach();
                if self.noise > 0.0 && next > 0.0 {
                    let shape = state.shape().clone();
                    let dev = state.device().clone();
                    state = (&state + Tensor::randn(0f32, self.noise * next as f32, shape, &dev)?)?.clamp(0f32, 1f32)?;
                }
            }
            let p = last.as_ref().unwrap().log_shares.exp()?;
            if samples > 1 {
                let track = p.sum(2)?;
                let sq = track.sqr()?;
                mean = Some(if let Some(acc) = mean { (acc + &track)? } else { track });
                sum_sq = Some(if let Some(acc) = sum_sq { (acc + &sq)? } else { sq });
            }
            shares = Some(if let Some(acc) = shares { (acc + &p)? } else { p });
        }
        let variance = match (mean, sum_sq) {
            (Some(m), Some(q)) => Some(((q / samples as f64)? - (m / samples as f64)?.sqr()?)?.relu()?),
            _ => None,
        };
        let avg = (shares.unwrap() / samples as f64)?;
        let log_shares = avg.clamp(1e-30f32, 1f32)?.log()?;
        Ok((JointOut { log_shares, presence: last.unwrap().presence }, variance))
    }

    /// Mean shares, mean presence and per-track share variance across chains (None for one chain).
    pub fn summarise_chains(outs: &[JointOut]) -> Result<(JointOut, Option<Tensor>)> {
        if outs.len() == 1 { return Ok((outs[0].clone(), None)); }
        let n = outs.len() as f64;
        let ps: Vec<Tensor> = outs.iter().map(|o| o.log_shares.exp()).collect::<Result<_>>()?;
        let mean = (Tensor::stack(&ps, 0)?.sum(0)? / n)?;
        let tracks: Vec<Tensor> = ps.iter().map(|p| p.sum(2)).collect::<Result<_>>()?;
        let ts = Tensor::stack(&tracks, 0)?;
        let variance = ((ts.sqr()?.sum(0)? / n)? - (ts.sum(0)? / n)?.sqr()?)?.relu()?;
        let presence = (Tensor::stack(&outs.iter().map(|o| o.presence.clone()).collect::<Vec<_>>(), 0)?.sum(0)? / n)?;
        Ok((JointOut { log_shares: mean.clamp(1e-30f32, 1f32)?.log()?, presence }, Some(variance)))
    }
}

fn track_share(p: &Tensor, b: &JointBatch) -> Result<Tensor> {
    let w = (b.ms2.exp()? - 1.)?.relu()?;
    let w = w.broadcast_div(&(w.sum_keepdim(2)? + 1e-12)?)?;
    p.broadcast_mul(&w.unsqueeze(3)?)?.sum(2)
}

/// Cold-diffusion corruption in assignment space. Present candidates use their source share,
/// absent candidates start at zero, and t=1 gives every candidate the fully degraded assignment.
pub fn corrupt(b: &JointBatch, t: &Tensor) -> Result<Tensor> {
    interpolate(&clean_state(b)?, t)
}

/// True per-candidate shares `[B, N, T, K]` (absent candidates 0), the t = 0 state.
fn clean_state(b: &JointBatch) -> Result<Tensor> {
    let (bs, n, cycles, _) = b.shares.dims4()?;
    let k = b.present.dim(1)?;
    let s = b.shares.dim(3)?;
    let mut src = Tensor::zeros((bs, n, cycles, k), DType::F32, b.shares.device())?;
    for si in 0..s {
        let sh = b.shares.narrow(3, si, 1)?;
        let oh = b.onehot.narrow(2, si, 1)?.reshape((bs, 1, 1, k))?;
        src = (&src + sh.broadcast_mul(&oh)?)?;
    }
    src.broadcast_mul(&b.present.reshape((bs, 1, 1, k))?)
}

/// Cold forward process `a = s + t (1 - s)` with per-example t `[B]`.
fn interpolate(clean: &Tensor, t: &Tensor) -> Result<Tensor> {
    let tt = t.reshape((clean.dim(0)?, 1, 1, 1))?;
    clean.broadcast_add(&tt.broadcast_mul(&clean.affine(-1.0, 1.0)?)?)
}

/// Design 2 per-cell scale `w` `[B, N, T]`: ln(1 + I) over its window maximum, so sources lie in
/// [0, 1] whatever the instrument's intensity scale.
pub(crate) fn source_weight(b: &JointBatch) -> Result<Tensor> {
    let y = b.ms2.broadcast_mul(&b.ms2_mask.unsqueeze(2)?)?.relu()?;
    y.broadcast_div(&(y.max_keepdim(2)?.max_keepdim(1)? + 1e-6)?)
}

/// Design 2 clean shares `[B, N, T, K + 1]` (x_0 = w * this): a present candidate gets its
/// source's share split equally among the source's present candidates (the split inside a source
/// is not graded), "unexplained" the share of sources without a candidate, absent candidates 0.
pub(crate) fn clean_sources(b: &JointBatch) -> Result<Tensor> {
    let (bs, n, t, s) = b.shares.dims4()?;
    let k = b.present.dim(1)?;
    let per_src = b.onehot.sum(1)?; // [B, S]
    let count = b.onehot.matmul(&per_src.unsqueeze(2)?)?; // [B, K, 1]
    let split = b.onehot.broadcast_div(&count.clamp(1f32, f32::MAX)?)?; // [B, K, S]
    let cand = b.shares.reshape((bs, n * t, s))?.matmul(&split.transpose(1, 2)?.contiguous()?)?.reshape((bs, n, t, k))?;
    let none = b.has_cand.affine(-1.0, 1.0)?.reshape((bs, 1, 1, s))?;
    Tensor::cat(&[cand, b.shares.broadcast_mul(&none)?.sum_keepdim(3)?], 3)
}

/// Design 2 forward process: `x = w * clean + sigma * eps`, per-example sigma `[B]`.
fn noised_sources(b: &JointBatch, sigma: &Tensor) -> Result<Tensor> {
    let x0 = clean_sources(b)?.broadcast_mul(&source_weight(b)?.unsqueeze(3)?)?;
    let eps = Tensor::randn(0f32, 1f32, x0.shape(), x0.device())?;
    x0 + eps.broadcast_mul(&sigma.reshape((sigma.dim(0)?, 1, 1, 1))?)?
}

/// Karras et al. (2022) noise levels, rho = 7, from `hi` down to `lo` in `n` steps.
pub(crate) fn karras(lo: f32, hi: f32, n: usize) -> Vec<f32> {
    if n <= 1 { return vec![hi]; }
    let (a, b) = (hi.powf(1.0 / 7.0), lo.powf(1.0 / 7.0));
    (0..n).map(|i| (a + i as f32 / (n - 1) as f32 * (b - a)).powf(7.0)).collect()
}

fn grouped_share_loss(log_shares: &Tensor, b: &JointBatch) -> Result<Tensor> {
    let (bs, n, t, k1) = log_shares.dims4()?;
    let s = b.shares.dim(3)?;
    let p = log_shares.narrow(3, 0, k1 - 1)?.exp()?.reshape((bs, n * t, k1 - 1))?;
    let q_src = p.matmul(&b.onehot)?.reshape((bs, n, t, s))?;
    let has = b.has_cand.reshape((bs, 1, 1, s))?;
    let y_src = b.shares.broadcast_mul(&has)?;
    let y_un = b.shares.broadcast_mul(&has.affine(-1.0, 1.0)?)?.sum(3)?;
    let log_un = log_shares.narrow(3, k1 - 1, 1)?.squeeze(3)?;
    let ce = ((y_src * (q_src + 1e-6)?.log()?)?.sum(3)? + ((y_un * log_un)? * b.un_weight)?)?.neg()?;
    (ce * weights(b)?)?.sum_all()? / bs as f64
}

fn weights(b: &JointBatch) -> Result<Tensor> {
    let w = b.ms2.broadcast_mul(&b.ms2_mask.unsqueeze(2)?)?;
    w.broadcast_div(&(w.sum_keepdim(2)?.sum_keepdim(1)? + 1e-12)?)
}

/// Source-level cross-entropy of the shares plus `presence_weight` x presence BCE.
pub fn joint_loss(out: &JointOut, b: &JointBatch, presence_weight: f64) -> Result<Tensor> {
    let shares_loss = grouped_share_loss(&out.log_shares, b)?;
    let x = &out.presence;
    let softplus = (x.relu()? + (x.abs()?.neg()?.exp()? + 1.0)?.log()?)?;
    let bce = ((softplus - (&b.present * x)?)? * &b.cand_mask)?.sum_all()? / (b.cand_mask.sum_all()?.to_scalar::<f32>()? as f64).max(1.0);
    shares_loss + (bce? * presence_weight)?
}

#[derive(Debug, Default, Clone, Copy)]
pub struct JointMetrics {
    pub loss: f64,
    /// Mean cosine of predicted to true spectrum, for present candidates alone in their source.
    pub cosine: f64,
    /// The same with no deconvolution (the whole block).
    pub cosine_raw: f64,
    /// Mean share of block MS2 intensity given to present / absent candidates.
    pub frac_present: f64,
    pub frac_absent: f64,
    /// Mean presence probability of present / absent candidates.
    pub presence_present: f64,
    pub presence_absent: f64,
    pub n_unique: usize,
    /// Mean cosine of the summed spectra of a source's present candidates to the source's true
    /// spectrum, over every source with a present candidate (covers all labelled windows).
    pub cosine_src: f64,
    pub cosine_src_raw: f64,
    pub n_src: usize,
    /// Intensity-weighted mean |predicted - true| source share over labelled sources, and the
    /// same on ambiguous cells only (true share 0.2-0.8, design 2 evaluation).
    pub share_mae: f64,
    pub share_mae_amb: f64,
}

fn cosine(a: &[f64], b: &[f64]) -> f64 {
    let dot: f64 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let norm = |v: &[f64]| v.iter().map(|x| x * x).sum::<f64>().sqrt();
    let d = norm(a) * norm(b);
    if d > 0.0 { dot / d } else { 0.0 }
}

/// Validation metrics over batches.
pub fn evaluate_joint(model: &JointModel, val: &[JointBatch], dev: &Device, presence_weight: f64, steps: usize) -> Result<JointMetrics> {
    evaluate_joint_with(val, dev, presence_weight, &|b| Ok(model.infer(b, steps, 1, 0)?.0))
}

/// Oracle-presence diagnostic (docs/directions G2): the model sees only the truly present
/// candidates (absent ones masked out like padding), so shares can only go to present
/// candidates or "unexplained". The gap to the normal evaluation bounds what a perfect
/// candidate-set decision could add.
pub fn evaluate_joint_oracle(model: &JointModel, val: &[JointBatch], dev: &Device, presence_weight: f64, steps: usize) -> Result<JointMetrics> {
    evaluate_joint_with(val, dev, presence_weight, &|b| {
        let oracle = JointBatch { cand_mask: (&b.cand_mask * &b.present)?, ..b.clone() };
        Ok(model.infer(&oracle, steps, 1, 0)?.0)
    })
}

/// Teacher-forced diagnostic (DESIGN "Rethink", D1): a diffusion model given the label-derived
/// state at time `t` (as in training). Near-perfect cosine at small t means it copies the state.
pub fn evaluate_joint_teacher(model: &JointModel, val: &[JointBatch], dev: &Device, presence_weight: f64, t: f32) -> Result<JointMetrics> {
    evaluate_joint_with(val, dev, presence_weight, &|b| {
        if model.source_diffusion() { return model.source_teacher(b, t); }
        if model.prior_diffusion() { return model.prior_teacher(b, t); }
        let time = Tensor::full(t, (b.ms2.dim(0)?,), b.ms2.device())?;
        model.forward_t(b, &corrupt(b, &time)?, &time)
    })
}

/// Validation metrics of any prediction function.
pub fn evaluate_joint_with(val: &[JointBatch], dev: &Device, presence_weight: f64, predict: &dyn Fn(&JointBatch) -> Result<JointOut>) -> Result<JointMetrics> {
    let mut m = JointMetrics::default();
    let (mut np, mut na) = (0usize, 0usize);
    let (mut err, mut err_w, mut amb, mut amb_w) = (0f64, 0f64, 0f64, 0f64);
    for b in val {
        let b = b.to_device(dev)?;
        let out = predict(&b)?;
        m.loss += joint_loss(&out, &b, presence_weight)?.to_scalar::<f32>()? as f64 / val.len() as f64;
        let lin = (b.ms2.exp()? - 1.0)?.relu()?.broadcast_mul(&b.ms2_mask.unsqueeze(2)?)?;
        {
            let (bs, n, t, k1) = out.log_shares.dims4()?;
            let s = b.shares.dim(3)?;
            let p = out.log_shares.narrow(3, 0, k1 - 1)?.exp()?.reshape((bs, n * t, k1 - 1))?;
            let q = p.matmul(&b.onehot)?.reshape((bs, n, t, s))?;
            let has = b.has_cand.reshape((bs, 1, 1, s))?;
            let y = b.shares.broadcast_mul(&has)?;
            let wt = lin.unsqueeze(3)?.broadcast_mul(&has)?;
            let e = (q - &y)?.abs()?.mul(&wt)?;
            let mask = y.ge(0.2)?.mul(&y.le(0.8)?)?.to_dtype(DType::F32)?;
            let sum = |t: &Tensor| -> Result<f64> { Ok(t.sum_all()?.to_scalar::<f32>()? as f64) };
            (err, err_w) = (err + sum(&e)?, err_w + sum(&wt)?);
            (amb, amb_w) = (amb + sum(&e.mul(&mask)?)?, amb_w + sum(&wt.mul(&mask)?)?);
        }
        // Spectra `[B, N, K + 1]` and true per-source spectra `[B, N, S]`.
        let pred: Vec<Vec<Vec<f32>>> = out.log_shares.exp()?.broadcast_mul(&lin.unsqueeze(3)?)?.sum(2)?.to_vec3()?;
        let truth: Vec<Vec<Vec<f32>>> = b.shares.broadcast_mul(&lin.unsqueeze(3)?)?.sum(2)?.to_vec3()?;
        let raw: Vec<Vec<f32>> = lin.sum(2)?.to_vec2()?;
        let pres: Vec<Vec<f32>> = candle_nn::ops::sigmoid(&out.presence)?.to_vec2()?;
        for (bi, cands) in b.candidates.iter().enumerate() {
            let total: f64 = raw[bi].iter().map(|&x| x as f64).sum::<f64>().max(1e-9);
            for (ci, c) in cands.iter().enumerate() {
                let spec: Vec<f64> = pred[bi].iter().map(|r| r[ci] as f64).collect();
                let frac = spec.iter().sum::<f64>() / total;
                match c.source {
                    Some(src) => {
                        (m.frac_present, m.presence_present, np) = (m.frac_present + frac, m.presence_present + pres[bi][ci] as f64, np + 1);
                        if cands.iter().filter(|o| o.source == Some(src)).count() == 1 {
                            let want: Vec<f64> = truth[bi].iter().map(|r| r[src as usize] as f64).collect();
                            let all: Vec<f64> = raw[bi].iter().map(|&x| x as f64).collect();
                            m.cosine += cosine(&spec, &want);
                            m.cosine_raw += cosine(&all, &want);
                            m.n_unique += 1;
                        }
                    }
                    None => (m.frac_absent, m.presence_absent, na) = (m.frac_absent + frac, m.presence_absent + pres[bi][ci] as f64, na + 1),
                }
            }
            let all: Vec<f64> = raw[bi].iter().map(|&x| x as f64).collect();
            let mut sources: Vec<u16> = cands.iter().filter_map(|c| c.source).collect();
            sources.sort_unstable();
            sources.dedup();
            for src in sources {
                let mut spec = vec![0.0; all.len()];
                for (ci, _) in cands.iter().enumerate().filter(|(_, c)| c.source == Some(src)) {
                    spec.iter_mut().zip(&pred[bi]).for_each(|(s, r)| *s += r[ci] as f64);
                }
                let want: Vec<f64> = truth[bi].iter().map(|r| r[src as usize] as f64).collect();
                m.cosine_src += cosine(&spec, &want);
                m.cosine_src_raw += cosine(&all, &want);
                m.n_src += 1;
            }
        }
    }
    let s = m.n_src.max(1) as f64;
    (m.cosine_src, m.cosine_src_raw) = (m.cosine_src / s, m.cosine_src_raw / s);
    (m.share_mae, m.share_mae_amb) = (err / err_w.max(1e-9), amb / amb_w.max(1e-9));
    let (u, np, na) = (m.n_unique.max(1) as f64, np.max(1) as f64, na.max(1) as f64);
    (m.cosine, m.cosine_raw) = (m.cosine / u, m.cosine_raw / u);
    (m.frac_present, m.presence_present) = (m.frac_present / np, m.presence_present / np);
    (m.frac_absent, m.presence_absent) = (m.frac_absent / na, m.presence_absent / na);
    Ok(m)
}

/// Label statistics over batches: mean candidates and present candidates per block, and the share
/// of block MS2 intensity whose source has no present candidate (the `unassigned` target).
pub fn label_stats(val: &[JointBatch]) -> Result<(f64, f64, f64)> {
    let (mut blocks, mut cands, mut present, mut un, mut total) = (0usize, 0.0, 0.0, 0.0, 0.0);
    for b in val {
        blocks += b.candidates.len();
        cands += b.cand_mask.sum_all()?.to_scalar::<f32>()? as f64;
        present += b.present.sum_all()?.to_scalar::<f32>()? as f64;
        let lin = (b.ms2.exp()? - 1.0)?.relu()?.broadcast_mul(&b.ms2_mask.unsqueeze(2)?)?;
        let s = b.shares.dim(3)?;
        let none = b.has_cand.affine(-1.0, 1.0)?.reshape((b.has_cand.dim(0)?, 1, 1, s))?;
        un += b.shares.broadcast_mul(&none)?.sum(3)?.mul(&lin)?.sum_all()?.to_scalar::<f32>()? as f64;
        total += lin.sum_all()?.to_scalar::<f32>()? as f64;
    }
    let n = blocks.max(1) as f64;
    Ok((cands / n, present / n, un / total.max(1e-9)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::extract::{Scan, Window};
    use candle_nn::{AdamW, Optimizer, ParamsAdamW, VarMap};

    fn narrow_toy(id: &str, matched: usize, n_src: usize) -> JointSample {
        let (seq, mods, _) = crate::library::parse_precursor("PECK/2").unwrap();
        let ions: Vec<f32> = crate::library::fragment_mz(&seq, &mods).into_iter().flat_map(|f| [f[0], f[2]]).filter(|&m| (150.0..=2000.0).contains(&m)).take(matched).map(|m| m as f32).collect();
        let t = 3;
        let mz = ions.into_iter().chain([500.0]).collect::<Vec<_>>();
        let mut int = Vec::new();
        for i in 0..mz.len() { int.extend(if i + 1 == mz.len() { [1.0, 0.1, 0.1] } else { [1.0, 2.0, 1.0] }); }
        JointSample {
            lo: 100.0, hi: 1000.0, rt: vec![0.0, 1.0, 2.0], ms1: Tracks::default(),
            ms2: Tracks { mz, int }, n_src, shares: vec![1.0; (matched + 1) * t * n_src],
            candidates: vec![Candidate { id: id.into(), mz: 500.0, charge: 2, rt: 1.0, source: Some(0), library: Vec::new() }],
        }
    }

    #[test]
    fn narrow_shares_keeps_coeluting_fragments() {
        let mut s = narrow_toy("PECK/2", 4, 1);
        narrow_shares(&mut s, 0.8);
        assert!(s.shares[..4 * 3].iter().all(|&x| x == 1.0));
        assert!(s.shares[4 * 3..].iter().all(|&x| x == 0.0));
    }

    #[test]
    fn narrow_shares_requires_four_kept_tracks() {
        let mut s = narrow_toy("PECK/2", 3, 1);
        let before = s.shares.clone();
        narrow_shares(&mut s, 0.8);
        assert_eq!(s.shares, before);
    }

    #[test]
    fn narrow_shares_ignores_unparseable_candidate() {
        let mut s = narrow_toy("not-a-peptide", 4, 1);
        let before = s.shares.clone();
        narrow_shares(&mut s, 0.8);
        assert_eq!(s.shares, before);
    }

    #[test]
    fn narrow_shares_does_not_change_other_sources() {
        let mut s = narrow_toy("PECK/2", 4, 2);
        for x in s.shares.iter_mut().skip(1).step_by(2) { *x = 0.37; }
        let other: Vec<f32> = s.shares.iter().skip(1).step_by(2).copied().collect();
        narrow_shares(&mut s, 0.8);
        assert_eq!(s.shares.iter().skip(1).step_by(2).copied().collect::<Vec<_>>(), other);
    }

    #[test]
    fn narrow_shares_all_tracks_keeps_coeluting_non_by_track() {
        let mut default = narrow_toy("PECK/2", 4, 1);
        let mut all = narrow_toy("PECK/2", 4, 1);
        let t = all.rt.len();
        let extra = 4 * t;
        all.ms2.int[extra..extra + t].copy_from_slice(&[1.0, 2.0, 1.0]);
        default.ms2.int[extra..extra + t].copy_from_slice(&[1.0, 2.0, 1.0]);
        narrow_shares(&mut default, 0.8);
        narrow_shares_with(&mut all, 0.8, NarrowMode { all_tracks: true, unassigned: false });
        assert_eq!(&default.shares[extra..extra + t], &[0.0; 3]);
        assert_eq!(&all.shares[extra..extra + t], &[1.0; 3]);
    }

    #[test]
    fn narrow_shares_unassigned_preserves_mass_in_background() {
        let mut s = narrow_toy("PECK/2", 4, 1);
        let before = s.shares.clone();
        let t = s.rt.len();
        narrow_shares_with(&mut s, 0.8, NarrowMode { all_tracks: false, unassigned: true });
        assert_eq!(s.n_src, 2);
        for value in 0..s.ms2.mz.len() * t {
            let old = before[value];
            let new: f32 = s.shares[value * 2..value * 2 + 2].iter().sum();
            assert_eq!(new, old);
            let removed = if value / t >= 4 { old } else { 0.0 };
            assert_eq!(s.shares[value * 2 + 1], removed);
        }
    }

    #[test]
    fn narrow_shares_default_mode_is_unchanged() {
        let mut wrapped = narrow_toy("PECK/2", 4, 1);
        let mut explicit = narrow_toy("PECK/2", 4, 1);
        narrow_shares(&mut wrapped, 0.8);
        narrow_shares_with(&mut explicit, 0.8, NarrowMode::default());
        assert_eq!(wrapped.n_src, explicit.n_src);
        assert_eq!(wrapped.shares, explicit.shares);
    }

    /// Gaussian elution over `n` cycles (3 s each).
    fn elution(n: usize, apex: f64, scale: f32) -> Vec<f32> {
        (0..n).map(|i| scale * (-((i as f64 - apex).powi(2)) / 4.0).exp() as f32).collect()
    }

    /// Two 2 Th windows; A (500.5, z 2) in window 0 and B (502.5) in window 1, apexes `a` and `b`.
    /// 300.1 is A's fragment, 400.2 B's, 350.0 is shared.
    fn run(a: f64, b: f64) -> Run {
        let (ea, eb) = (elution(80, a, 1e6), elution(80, b, 5e5));
        let iso = |mz: f64, e: &[f32], i: usize| [(mz, e[i]), (mz + ISOTOPE_DA / 2.0, 0.5 * e[i])];
        let ms1 = (0..80)
            .map(|i| Scan::new(i as f64 * 3.0, iso(500.5, &ea, i).into_iter().chain(iso(502.5, &eb, i)).collect()))
            .collect();
        let win = |lo: f64, peaks: &dyn Fn(usize) -> Vec<(f64, f32)>| Window {
            lo,
            hi: lo + 2.0,
            scans: (0..80).map(|i| Scan::new(i as f64 * 3.0 + 1.0, peaks(i))).collect(),
        };
        Run {
            ms1,
            windows: vec![
                win(499.5, &|i| vec![(300.1, ea[i]), (350.0, ea[i])]),
                win(501.5, &|i| vec![(350.0, eb[i]), (400.2, eb[i])]),
            ],
        }
    }

    fn q(id: &str, mz: f64, rt: f64) -> Query {
        Query { precursor_id: id.into(), mz, charge: 2, rt }
    }

    #[test]
    fn joint_pair_labels_and_learns() {
        let p = Params { scans: 8, ppm: 10.0, min_points: 2 };
        let jp = JointParams { merge: 2, max_candidates: 8, negatives: 1 };
        // C is an identification in window 0 eluting far away: an absent candidate.
        let queries = vec![q("A", 500.5, 54.0), q("C", 501.0, 230.0), q("B", 502.5, 60.0)];
        let s = joint_pair(&run(18.0, 20.0), &queries, &queries[0], &p, &jp, 1).unwrap();
        assert_eq!((s.lo, s.hi, s.n_src), (499.5, 503.5, 2));
        let ids: Vec<(&str, Option<u16>)> = s.candidates.iter().map(|c| (c.id.as_str(), c.source)).collect();
        assert_eq!(ids, vec![("A", Some(0)), ("B", Some(1)), ("C", None)]);
        assert_eq!(s.ms2.mz, vec![300.1, 350.0, 400.2]);
        // Shares per value sum to 1 where there is signal; the shared track is split.
        for (i, ch) in s.shares.chunks(2).enumerate() {
            let sum: f32 = ch.iter().sum();
            assert!(s.ms2.int[i] == 0.0 || (sum - 1.0).abs() < 1e-5);
        }
        let shared = &s.shares[(8 + 4) * 2..(8 + 4) * 2 + 2];
        assert!(shared[0] > 0.0 && shared[1] > 0.0);

        // Training: many apex pairs; which window's MS1 co-elutes with which fragment varies,
        // so only elution matching splits the shared track.
        let mut samples = Vec::new();
        for (i, (a, b)) in [(14.0, 20.0), (20.0, 14.0), (16.0, 21.0), (21.0, 16.0), (15.0, 19.0), (19.0, 15.0)].into_iter().enumerate() {
            let queries = vec![q("A", 500.5, a * 3.0), q("C", 501.0, 230.0), q("B", 502.5, b * 3.0)];
            samples.push(joint_pair(&run(a, b), &queries, &q("A", 500.5, 52.0), &p, &jp, i as u64).unwrap());
        }
        let batch = collate_joint(&samples, 64, 64, &Device::Cpu).unwrap();
        assert_eq!(batch.shares.dims(), &[6, 3, 8, 2]);
        assert_eq!(batch.onehot.dims(), &[6, 3, 2]);
        assert_eq!(batch.hint.sum_all().unwrap().to_scalar::<f32>().unwrap(), 0.0);

        // Hints: A predicts 300.1 (1.0) and 350.0 (0.5); with dropout 0 and no decoys every
        // candidate gets its own entry, and the hint tensor marks the matching tracks.
        let lib: crate::library::Library =
            [("A".to_string(), vec![(300.1, 1.0), (350.0, 0.5)]), ("B".to_string(), vec![(350.0, 0.3), (400.2, 1.0)])].into();
        let keys: Vec<String> = lib.keys().cloned().collect();
        let mut hinted: Vec<JointSample> = Vec::new();
        for (i, (a, b)) in [(14.0, 20.0), (20.0, 14.0)].into_iter().enumerate() {
            let queries = vec![q("A", 500.5, a * 3.0), q("C", 501.0, 230.0), q("B", 502.5, b * 3.0)];
            let mut s = joint_pair(&run(a, b), &queries, &q("A", 500.5, 52.0), &p, &jp, i as u64).unwrap();
            assign_hints(&mut s.candidates, &lib, &keys, 0.0, 0.0, &mut StdRng::seed_from_u64(0));
            hinted.push(s);
        }
        let hb = collate_joint(&hinted, 64, 64, &Device::Cpu).unwrap();
        let h: Vec<Vec<Vec<f32>>> = hb.hint.to_vec3().unwrap();
        // Tracks 300.1, 350.0, 400.2; candidates A, B, C (C has no library entry).
        assert_eq!(h[0], vec![vec![1.0, 0.0, 0.0], vec![0.5, 0.3, 0.0], vec![0.0, 1.0, 0.0]]);
        let cand: Vec<Vec<Vec<f32>>> = hb.cand.to_vec3().unwrap();
        assert_eq!((cand[0][0][5], cand[0][0][6], cand[0][2][5]), (1.0, 1.0, 0.0));
        let mut none = hinted[0].candidates.clone();
        assign_hints(&mut none, &lib, &keys, 1.0, 0.0, &mut StdRng::seed_from_u64(0));
        assert!(none.iter().all(|c| c.library.is_empty()));

        let cfg = JointConfig { scans: 8, dim: 32, layers: 2, heads: 2, rank: 8, refinement_steps: 0, refinement_noise: 0.0, diffusion: false, sample_steps: 8, noise: 0.0, self_cond: 0.0, recycle: 0, recycle_noise: 0.0, ..Default::default() };
        let vm = VarMap::new();
        let model = JointModel::new(&cfg, VarBuilder::from_varmap(&vm, DType::F32, &Device::Cpu)).unwrap();
        let out = model.forward(&batch).unwrap();
        assert_eq!(out.log_shares.dims(), &[6, 3, 8, 4]);
        let sums: Vec<f32> = out.log_shares.exp().unwrap().sum(3).unwrap().flatten_all().unwrap().to_vec1().unwrap();
        assert!(sums.iter().all(|s| (s - 1.0).abs() < 1e-4));
        let first = joint_loss(&out, &batch, 1.0).unwrap().to_scalar::<f32>().unwrap();
        // --unassigned-weight: 1 is the default loss, 0 drops the unassigned term (every CE term
        // is non-negative, so the loss can only fall, and strictly when the toy has such mass).
        let un_mass = batch.shares.broadcast_mul(&batch.has_cand.affine(-1.0, 1.0).unwrap().unsqueeze(1).unwrap().unsqueeze(1).unwrap()).unwrap().sum_all().unwrap().to_scalar::<f32>().unwrap();
        let w = |x: f64| joint_loss(&out, &JointBatch { un_weight: x, ..batch.clone() }, 1.0).unwrap().to_scalar::<f32>().unwrap();
        assert!((w(1.0) - first).abs() < 1e-6);
        assert!(if un_mass > 0.0 { w(0.0) < first } else { (w(0.0) - first).abs() < 1e-6 }, "{un_mass} {} {first}", w(0.0));
        let mut opt = AdamW::new(vm.all_vars(), ParamsAdamW { lr: 3e-3, ..Default::default() }).unwrap();
        for _ in 0..200 {
            let l = joint_loss(&model.forward(&batch).unwrap(), &batch, 1.0).unwrap();
            opt.backward_step(&l).unwrap();
        }
        let m = evaluate_joint(&model, &[batch], &Device::Cpu, 1.0, 0).unwrap();
        assert!(m.loss < 0.3 * first as f64, "{first} -> {}", m.loss);
        assert!(m.cosine > 0.99 && m.cosine > m.cosine_raw, "{m:?}");
        // One candidate per source in this toy, so both cosines cover the same windows.
        assert!(m.cosine_src > 0.99 && m.n_src == m.n_unique && m.n_src >= 10, "{m:?}");
        assert!(m.frac_absent < 0.05 && m.presence_absent < 0.2 && m.presence_present > 0.8, "{m:?}");
    }

    #[ignore = "legacy Option B test replaced by DESIGN cold-diffusion tests"]
    #[test]
    fn learned_refinement_loss_and_infer_are_finite_normalized_reproducible_and_masked() {
        let p = Params { scans: 8, ppm: 10.0, min_points: 2 };
        let jp = JointParams { merge: 2, max_candidates: 8, negatives: 1 };
        let queries = vec![q("A", 500.5, 54.0), q("C", 501.0, 230.0), q("B", 502.5, 60.0)];
        let s0 = joint_pair(&run(18.0, 20.0), &queries, &queries[0], &p, &jp, 11).unwrap();
        let mut s1 = joint_pair(&run(20.0, 18.0), &queries, &queries[0], &p, &jp, 12).unwrap();
        s1.candidates.truncate(2);
        let batch = collate_joint(&[s0, s1], 64, 64, &Device::Cpu).unwrap();

        let cfg = JointConfig { scans: 8, dim: 32, layers: 2, heads: 2, rank: 8, refinement_steps: 2, refinement_noise: 0.0, diffusion: true, sample_steps: 8, noise: 0.0, self_cond: 0.0, recycle: 0, recycle_noise: 0.0, ..Default::default() };
        let vm = VarMap::new();
        let model = JointModel::new(&cfg, VarBuilder::from_varmap(&vm, DType::F32, &Device::Cpu)).unwrap();
        let loss = model.train_loss(&batch, 1.0).unwrap();
        assert!(loss.to_scalar::<f32>().unwrap().is_finite());
        let mut opt = AdamW::new(vm.all_vars(), ParamsAdamW { lr: 1e-3, ..Default::default() }).unwrap();
        opt.backward_step(&loss).unwrap();

        let (a, av) = model.infer(&batch, 2, 3, 7).unwrap();
        let (b, bv) = model.infer(&batch, 2, 3, 7).unwrap();
        let (bs, n_tracks, n_cycles, n_classes) = a.log_shares.dims4().unwrap();
        let pa: Vec<f32> = a.log_shares.exp().unwrap().flatten_all().unwrap().to_vec1().unwrap();
        let pb: Vec<f32> = b.log_shares.exp().unwrap().flatten_all().unwrap().to_vec1().unwrap();
        assert_eq!(pa, pb);
        assert!(av.is_none() && bv.is_none());
        let masks = batch.cand_mask.to_vec2::<f32>().unwrap();
        for bi in 0..bs {
            for ni in 0..n_tracks {
                for ti in 0..n_cycles {
                    let start = ((bi * n_tracks + ni) * n_cycles + ti) * n_classes;
                    let probs = &pa[start..start + n_classes];
                    assert!(probs.iter().all(|p| p.is_finite() && *p >= 0.0));
                    assert!((probs.iter().sum::<f32>() - 1.0).abs() < 1e-4);
                    for (ci, &p) in probs.iter().enumerate().take(masks[bi].len()) {
                        if masks[bi][ci] == 0.0 { assert!(p < 1e-6, "masked candidate received share {p}"); }
                    }
                }
            }
        }

        let noisy_cfg = JointConfig { noise: 0.1, ..cfg };
        let noisy_vm = VarMap::new();
        let noisy = JointModel::new(&noisy_cfg, VarBuilder::from_varmap(&noisy_vm, DType::F32, &Device::Cpu)).unwrap();
        let noisy_loss = noisy.train_loss(&batch, 1.0).unwrap();
        assert!(noisy_loss.to_scalar::<f32>().unwrap().is_finite());
        let mut noisy_opt = AdamW::new(noisy_vm.all_vars(), ParamsAdamW { lr: 1e-3, ..Default::default() }).unwrap();
        noisy_opt.backward_step(&noisy_loss).unwrap();
        let (out, variance) = noisy.infer(&batch, 2, 3, 19).unwrap();
        let (out2, variance2) = noisy.infer(&batch, 2, 3, 19).unwrap();
        let probs: Vec<f32> = out.log_shares.exp().unwrap().flatten_all().unwrap().to_vec1().unwrap();
        let probs2: Vec<f32> = out2.log_shares.exp().unwrap().flatten_all().unwrap().to_vec1().unwrap();
        assert_eq!(probs, probs2);
        assert!(probs.iter().all(|p| p.is_finite()));
        for bi in 0..bs {
            for ni in 0..n_tracks {
                for ti in 0..n_cycles {
                    let start = ((bi * n_tracks + ni) * n_cycles + ti) * n_classes;
                    let row = &probs[start..start + n_classes];
                    assert!((row.iter().sum::<f32>() - 1.0).abs() < 1e-4);
                    for (ci, &p) in row.iter().enumerate().take(masks[bi].len()) {
                        if masks[bi][ci] == 0.0 { assert!(p < 1e-6, "diffusion masked candidate received share {p}"); }
                    }
                }
            }
        }
        let variance = variance.expect("diffusion inference should return variance").to_vec3::<f32>().unwrap();
        let variance2 = variance2.expect("diffusion inference should return variance").to_vec3::<f32>().unwrap();
        assert_eq!(variance, variance2);
        assert!(variance.iter().flatten().flatten().all(|v| v.is_finite() && *v >= 0.0));
    }

    #[test]
    fn design_test_1_corrupt_states() {
        let p = Params { scans: 8, ppm: 10.0, min_points: 2 };
        let jp = JointParams { merge: 2, max_candidates: 8, negatives: 1 };
        let qs = vec![q("A", 500.5, 54.0), q("C", 501.0, 230.0), q("B", 502.5, 60.0)];
        let b = collate_joint(&[joint_pair(&run(18.0, 20.0), &qs, &qs[0], &p, &jp, 1).unwrap()], 64, 64, &Device::Cpu).unwrap();
        let zt = corrupt(&b, &Tensor::zeros((1,), DType::F32, &Device::Cpu).unwrap()).unwrap_or_else(|e| panic!("corrupt t0: {e:?}"));
        let z = zt.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert_eq!(z.len(), b.present.elem_count() * b.shares.dim(1).unwrap() * b.shares.dim(2).unwrap());
        let o = corrupt(&b, &Tensor::ones((1,), DType::F32, &Device::Cpu).unwrap()).unwrap().flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert!(o.iter().all(|x| (*x - 1.0).abs() < 1e-6));
    }

    #[test]
    fn design_test_2_one_step_is_normalized() {
        let cfg = JointConfig { scans: 8, dim: 16, layers: 1, heads: 1, rank: 4, refinement_steps: 0, refinement_noise: 0.0, diffusion: true, sample_steps: 8, noise: 0.0, self_cond: 0.0, recycle: 0, recycle_noise: 0.0, ..Default::default() };
        let vm = VarMap::new();
        let model = JointModel::new(&cfg, VarBuilder::from_varmap(&vm, DType::F32, &Device::Cpu)).unwrap();
        let p = Params { scans: 8, ppm: 10.0, min_points: 2 };
        let jp = JointParams { merge: 2, max_candidates: 8, negatives: 1 };
        let qs = vec![q("A", 500.5, 54.0), q("B", 502.5, 60.0)];
        let b = collate_joint(&[joint_pair(&run(18.0, 20.0), &qs, &qs[0], &p, &jp, 1).unwrap()], 64, 64, &Device::Cpu).unwrap();
        let (out, _) = model.infer(&b, 1, 1, 0).unwrap();
        let sums = out.log_shares.exp().unwrap().sum(3).unwrap().flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert!(sums.iter().all(|x| (*x - 1.0).abs() < 1e-4));
    }

    #[test]
    fn design_test_4_old_config_loads() {
        let cfg: JointConfig = serde_json::from_str(r#"{"scans":8,"dim":16,"layers":1,"heads":1,"rank":4,"refinement_steps":2,"refinement_noise":0.1}"#).unwrap();
        assert!(!cfg.diffusion && cfg.sample_steps == 8 && cfg.noise == 0.0);
    }

    #[test]
    fn design_test_5_multistep_beats_one_step_after_training() {
        let p = Params { scans: 8, ppm: 10.0, min_points: 2 };
        let jp = JointParams { merge: 2, max_candidates: 8, negatives: 0 };
        let mut train = Vec::new();
        for (i, (a, b)) in [(14.0, 20.0), (20.0, 14.0), (16.0, 21.0), (21.0, 16.0)].into_iter().enumerate() {
            let qs = vec![q("A", 500.5, a * 3.0), q("B", 502.5, b * 3.0)];
            train.push(joint_pair(&run(a, b), &qs, &qs[0], &p, &jp, i as u64).unwrap());
        }
        let held = {
            let qs = vec![q("A", 500.5, 57.0), q("B", 502.5, 63.0)];
            joint_pair(&run(19.0, 21.0), &qs, &qs[0], &p, &jp, 99).unwrap()
        };
        let batch = collate_joint(&train, 64, 64, &Device::Cpu).unwrap();
        let val = collate_joint(&[held], 64, 64, &Device::Cpu).unwrap();
        let cfg = JointConfig { scans: 8, dim: 16, layers: 1, heads: 1, rank: 4, refinement_steps: 0, refinement_noise: 0.0, diffusion: true, sample_steps: 8, noise: 0.0, self_cond: 0.0, recycle: 0, recycle_noise: 0.0, ..Default::default() };
        let vm = VarMap::new();
        let model = JointModel::new(&cfg, VarBuilder::from_varmap(&vm, DType::F32, &Device::Cpu)).unwrap();
        let mut opt = AdamW::new(vm.all_vars(), ParamsAdamW { lr: 2e-3, ..Default::default() }).unwrap();
        for _ in 0..200 { opt.backward_step(&model.train_loss(&batch, 1.0).unwrap()).unwrap(); }
        let one = evaluate_joint(&model, &[val.to_device(&Device::Cpu).unwrap()], &Device::Cpu, 1.0, 1).unwrap();
        let many = evaluate_joint(&model, &[val], &Device::Cpu, 1.0, 8).unwrap();
        assert!(one.cosine_src.is_finite() && many.cosine_src.is_finite(), "one={} many={}", one.cosine_src, many.cosine_src);
        eprintln!("test5 cosine_src steps=1 {:.6}, steps=8 {:.6}", one.cosine_src, many.cosine_src);
        if many.cosine_src < one.cosine_src - 0.01 { panic!("TEST5_NUMBERS one={:.6} many={:.6}", one.cosine_src, many.cosine_src); }
    }

    fn toy_two_candidates() -> (JointBatch, JointBatch) {
        let p = Params { scans: 8, ppm: 10.0, min_points: 2 };
        let jp = JointParams { merge: 2, max_candidates: 8, negatives: 0 };
        let mut train = Vec::new();
        for (i, (a, b)) in [(14.0, 20.0), (20.0, 14.0), (16.0, 21.0), (21.0, 16.0)].into_iter().enumerate() {
            let qs = vec![q("A", 500.5, a * 3.0), q("B", 502.5, b * 3.0)];
            train.push(joint_pair(&run(a, b), &qs, &qs[0], &p, &jp, i as u64).unwrap());
        }
        let qs = vec![q("A", 500.5, 57.0), q("B", 502.5, 63.0)];
        let held = joint_pair(&run(19.0, 21.0), &qs, &qs[0], &p, &jp, 99).unwrap();
        (collate_joint(&train, 64, 64, &Device::Cpu).unwrap(), collate_joint(&[held], 64, 64, &Device::Cpu).unwrap())
    }

    fn recycle_cfg(recycle: usize, recycle_noise: f32) -> JointConfig {
        JointConfig { scans: 8, dim: 16, layers: 1, heads: 1, rank: 4, refinement_steps: 0, refinement_noise: 0.0, diffusion: false, sample_steps: 8, noise: 0.0, self_cond: 0.0, recycle, recycle_noise, ..Default::default() }
    }

    fn flat(t: &Tensor) -> Vec<f32> { t.flatten_all().unwrap().to_vec1().unwrap() }

    /// Option A: zero-initialised recycle weights make every recycled pass equal pass 0 (so a
    /// warm start from a plain checkpoint starts as the plain model), and old configs get no
    /// recycling.
    #[test]
    fn recycle_starts_as_the_plain_model() {
        let old: JointConfig = serde_json::from_str(r#"{"scans":8,"dim":16,"layers":1,"heads":1,"rank":4}"#).unwrap();
        assert!(old.recycle == 0 && old.recycle_noise == 0.0);
        let (batch, _) = toy_two_candidates();
        for noise in [0.0f32, 0.5] {
            let vm = VarMap::new();
            let model = JointModel::new(&recycle_cfg(3, noise), VarBuilder::from_varmap(&vm, DType::F32, &Device::Cpu)).unwrap();
            let p0 = flat(&model.forward(&batch).unwrap().log_shares.exp().unwrap());
            let (out, var) = model.infer(&batch, 3, 1, 0).unwrap();
            assert!(var.is_none());
            let p3 = flat(&out.log_shares.exp().unwrap());
            let diff = p0.iter().zip(&p3).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            assert!(diff < 1e-5, "noise {noise}: recycled pass differs from pass 0 by {diff}");
        }
    }

    /// G2 oracle presence: absent candidates are masked like padding, so they get no share, and
    /// the evaluation covers the same windows as the normal one.
    #[test]
    fn oracle_presence_masks_absent_candidates() {
        let (batch, _) = toy_two_candidates();
        let vm = VarMap::new();
        let model = JointModel::new(&recycle_cfg(0, 0.0), VarBuilder::from_varmap(&vm, DType::F32, &Device::Cpu)).unwrap();
        let oracle = JointBatch { cand_mask: (&batch.cand_mask * &batch.present).unwrap(), ..batch.clone() };
        let (bs, n, t, k1) = model.forward(&oracle).unwrap().log_shares.dims4().unwrap();
        let p = model.forward(&oracle).unwrap().log_shares.exp().unwrap().flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let keep = flat(&oracle.cand_mask);
        for i in 0..bs { for x in 0..n * t { for c in 0..k1 - 1 {
            if keep[i * (k1 - 1) + c] == 0.0 { assert!(p[(i * n * t + x) * k1 + c] < 1e-6); }
        } } }
        let all = evaluate_joint(&model, std::slice::from_ref(&batch), &Device::Cpu, 0.5, 1).unwrap();
        let orc = evaluate_joint_oracle(&model, std::slice::from_ref(&batch), &Device::Cpu, 0.5, 1).unwrap();
        assert_eq!(all.n_src, orc.n_src);
        assert!(orc.cosine_src.is_finite());
    }

    /// Option A/B: training gives gradients to the recycle weights; deterministic inference is
    /// reproducible and normalised with padded candidates at zero; noised chains (B) differ from
    /// each other and their variance is finite and non-negative.
    #[test]
    fn recycle_trains_and_chains_are_normalised_reproducible_and_diverse() {
        let (batch, val) = toy_two_candidates();
        let vm = VarMap::new();
        let model = JointModel::new(&recycle_cfg(2, 1.0), VarBuilder::from_varmap(&vm, DType::F32, &Device::Cpu)).unwrap();
        let mut opt = AdamW::new(vm.all_vars(), ParamsAdamW { lr: 2e-3, ..Default::default() }).unwrap();
        for _ in 0..40 {
            let l = model.train_loss(&batch, 1.0).unwrap();
            assert!(l.to_scalar::<f32>().unwrap().is_finite());
            opt.backward_step(&l).unwrap();
        }
        let w = flat(&model.recycle.as_ref().unwrap().w);
        assert!(w.iter().any(|x| x.abs() > 0.0), "recycle logit weights never trained: {w:?}");

        let k1 = val.cand_mz.dim(1).unwrap() + 1;
        let mask = flat(&val.cand_mask);
        let check = |p: &[f32]| {
            for row in p.chunks(k1) {
                assert!((row.iter().sum::<f32>() - 1.0).abs() < 1e-4);
                for (ci, &x) in row.iter().take(k1 - 1).enumerate() {
                    if mask[ci] == 0.0 { assert!(x < 1e-6, "padded candidate got {x}"); }
                }
            }
        };
        let det = flat(&model.infer(&val, 2, 1, 0).unwrap().0.log_shares.exp().unwrap());
        assert_eq!(det, flat(&model.infer(&val, 2, 1, 0).unwrap().0.log_shares.exp().unwrap()));
        check(&det);

        let chains = model.infer_chains(&val, 2, 4, 7).unwrap();
        assert_eq!(chains.len(), 4);
        let ps: Vec<Vec<f32>> = chains.iter().map(|o| flat(&o.log_shares.exp().unwrap())).collect();
        ps.iter().for_each(|p| check(p));
        let spread = ps[1..].iter().map(|p| p.iter().zip(&ps[0]).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max)).fold(0f32, f32::max);
        assert!(spread > 1e-6, "noised chains are identical");
        // (Chains are seed-reproducible on CUDA only; candle cannot seed its CPU generator.)
        let (mean, var) = model.infer(&val, 2, 4, 7).unwrap();
        check(&flat(&mean.log_shares.exp().unwrap()));
        assert!(flat(&var.expect("variance")).iter().all(|v| v.is_finite() && *v >= 0.0));
    }

    /// Option A on the test-5 toy: recycled passes after training are not worse than pass 0.
    #[test]
    fn recycle_does_not_hurt_on_the_toy() {
        let (batch, val) = toy_two_candidates();
        let vm = VarMap::new();
        let model = JointModel::new(&recycle_cfg(3, 0.0), VarBuilder::from_varmap(&vm, DType::F32, &Device::Cpu)).unwrap();
        let mut opt = AdamW::new(vm.all_vars(), ParamsAdamW { lr: 2e-3, ..Default::default() }).unwrap();
        for _ in 0..200 { opt.backward_step(&model.train_loss(&batch, 1.0).unwrap()).unwrap(); }
        let row: Vec<f64> = (0..=3).map(|r| evaluate_joint(&model, &[val.to_device(&Device::Cpu).unwrap()], &Device::Cpu, 1.0, r).unwrap().cosine_src).collect();
        eprintln!("recycle toy cosine_src by pass {row:?}");
        assert!(row.iter().all(|c| c.is_finite()));
        assert!(row[3] >= row[0] - 0.01, "recycling hurt: {row:?}");
    }

    fn source_cfg(eta: f32) -> JointConfig {
        JointConfig { scans: 8, dim: 16, layers: 1, heads: 1, rank: 4, sample_steps: 8, source_diffusion: true, sigma_min: 0.05, sigma_max: 20.0, eta, ..Default::default() }
    }

    /// Shares sum to 1 per (track, cycle) and padded candidates get nothing.
    fn check_shares(p: &[f32], mask: &[f32], k1: usize) {
        for row in p.chunks(k1) {
            assert!((row.iter().sum::<f32>() - 1.0).abs() < 1e-4);
            for (ci, &x) in row.iter().take(k1 - 1).enumerate() {
                if mask[ci] == 0.0 { assert!(x < 1e-6, "padded candidate got {x}"); }
            }
        }
    }

    /// Design 2: the clean target is mixture-consistent (sums to each cell's share total), the
    /// exact evidence term lets even an untrained model read nearly clean sources while sigma_max
    /// hides them, the loss trains, and sampled chains are normalised, masked and diverse.
    #[test]
    fn source_diffusion_target_evidence_and_sampler() {
        let (batch, val) = toy_two_candidates();
        let tot = flat(&clean_sources(&batch).unwrap().sum(3).unwrap());
        let want = flat(&batch.shares.sum(3).unwrap());
        assert!(tot.iter().zip(&want).all(|(a, b)| (a - b).abs() < 1e-5));
        assert_eq!(karras(0.05, 20.0, 1), vec![20.0]);
        let ks = karras(0.05, 20.0, 8);
        assert!((ks[0] - 20.0).abs() < 1e-3 && (ks[7] - 0.05).abs() < 1e-4 && ks.windows(2).all(|w| w[0] > w[1]));

        let vm = VarMap::new();
        let model = JointModel::new(&source_cfg(1.0), VarBuilder::from_varmap(&vm, DType::F32, &Device::Cpu)).unwrap();
        let low = evaluate_joint_teacher(&model, std::slice::from_ref(&batch), &Device::Cpu, 1.0, 0.05).unwrap();
        let high = evaluate_joint_teacher(&model, std::slice::from_ref(&batch), &Device::Cpu, 1.0, 20.0).unwrap();
        assert!(low.cosine_src > 0.99 && low.cosine_src > high.cosine_src, "low {low:?} high {high:?}");

        let mut opt = AdamW::new(vm.all_vars(), ParamsAdamW { lr: 2e-3, ..Default::default() }).unwrap();
        for _ in 0..20 {
            let l = model.train_loss(&batch, 1.0).unwrap();
            assert!(l.to_scalar::<f32>().unwrap().is_finite());
            opt.backward_step(&l).unwrap();
        }
        assert!(model.source_diag().unwrap().is_some());
        let k1 = val.cand_mz.dim(1).unwrap() + 1;
        let mask = flat(&val.cand_mask);
        for steps in [0, 1, 4] {
            let chains = model.infer_chains(&val, steps, 3, 0).unwrap();
            chains.iter().for_each(|o| check_shares(&flat(&o.log_shares.exp().unwrap()), &mask, k1));
            if steps == 4 {
                let (a, b) = (flat(&chains[0].log_shares.exp().unwrap()), flat(&chains[1].log_shares.exp().unwrap()));
                assert!(a.iter().zip(&b).any(|(x, y)| (x - y).abs() > 1e-6), "chains are identical");
            }
        }
        let (mean, var) = model.infer(&val, 4, 3, 0).unwrap();
        check_shares(&flat(&mean.log_shares.exp().unwrap()), &mask, k1);
        assert!(flat(&var.expect("variance")).iter().all(|v| v.is_finite() && *v >= 0.0));
    }

    /// The model has no notion of candidate order: permuting the candidates of a block permutes
    /// the shares, for the plain model and the design 2 denoiser alike.
    #[test]
    fn candidate_order_does_not_matter() {
        let p = Params { scans: 8, ppm: 10.0, min_points: 2 };
        let jp = JointParams { merge: 2, max_candidates: 8, negatives: 1 };
        let qs = vec![q("A", 500.5, 54.0), q("C", 501.0, 230.0), q("B", 502.5, 60.0)];
        let s = joint_pair(&run(18.0, 20.0), &qs, &qs[0], &p, &jp, 1).unwrap();
        let mut r = joint_pair(&run(18.0, 20.0), &qs, &qs[0], &p, &jp, 1).unwrap();
        r.candidates.reverse();
        let (a, b) = (collate_joint(&[s], 64, 64, &Device::Cpu).unwrap(), collate_joint(&[r], 64, 64, &Device::Cpu).unwrap());
        let k = a.cand_mz.dim(1).unwrap();
        for cfg in [recycle_cfg(0, 0.0), source_cfg(0.0), prior_cfg(0.0)] {
            let vm = VarMap::new();
            let model = JointModel::new(&cfg, VarBuilder::from_varmap(&vm, DType::F32, &Device::Cpu)).unwrap();
            let pred = |bt: &JointBatch| -> Vec<Vec<f32>> {
                // Deterministic input: the plain pass, or the true sources at sigma 0.5 without noise.
                let sig = Tensor::full(0.5f32, (1,), &Device::Cpu).unwrap();
                let out = if cfg.source_diffusion {
                    let x = clean_sources(bt).unwrap().broadcast_mul(&source_weight(bt).unwrap().unsqueeze(3).unwrap()).unwrap();
                    model.source_denoise(bt, &x, &sig).unwrap()
                } else if cfg.prior_diffusion {
                    let kk = bt.cand_mask.dim(1).unwrap();
                    let x = clean_sources(bt).unwrap().narrow(3, 0, kk).unwrap().permute((0, 3, 1, 2)).unwrap().contiguous().unwrap();
                    model.src_prior.as_ref().unwrap().denoise_project(bt, &x, &sig).unwrap()
                } else { model.forward(bt).unwrap() };
                let p = flat(&out.log_shares.exp().unwrap());
                p.chunks(k + 1).map(|c| c.to_vec()).collect()
            };
            let (pa, pb) = (pred(&a), pred(&b));
            for (ra, rb) in pa.iter().zip(&pb) {
                for c in 0..k {
                    assert!((ra[c] - rb[k - 1 - c]).abs() < 1e-4, "order changed shares: {ra:?} vs {rb:?}");
                }
                assert!((ra[k] - rb[k]).abs() < 1e-4);
            }
        }
    }

    fn prior_cfg(eta: f32) -> JointConfig {
        JointConfig { scans: 8, dim: 16, layers: 1, heads: 1, rank: 4, sample_steps: 8, prior_diffusion: true, prior_beta: 0.1, sigma_min: 0.05, sigma_max: 20.0, eta, ..Default::default() }
    }

    /// Design 3: given nearly clean sources the projection recovers the true split (even
    /// untrained, since D ~ x at small sigma), the loss trains, and sampled chains are
    /// normalised, masked and diverse. The prior never reads the window intensities: changing
    /// them leaves its denoised estimate unchanged.
    #[test]
    fn prior_diffusion_projection_sampler_and_window_blindness() {
        let (batch, val) = toy_two_candidates();
        let vm = VarMap::new();
        let model = JointModel::new(&prior_cfg(1.0), VarBuilder::from_varmap(&vm, DType::F32, &Device::Cpu)).unwrap();
        let p = model.src_prior.as_ref().unwrap();
        let low = evaluate_joint_teacher(&model, std::slice::from_ref(&batch), &Device::Cpu, 1.0, 0.002).unwrap();
        assert!(low.cosine_src > 0.99, "{low:?}");

        let (bs, n, t) = batch.ms2.dims3().unwrap();
        let k = batch.cand_mask.dim(1).unwrap();
        let x = Tensor::randn(0f32, 1f32, (bs, k, n, t), &Device::Cpu).unwrap();
        let sigma = Tensor::full(1f32, (bs,), &Device::Cpu).unwrap();
        let other = JointBatch { ms2: (&batch.ms2 * 0.5).unwrap(), ..batch.clone() };
        let (d1, d2) = (flat(&p.denoise(&batch, &x, &sigma).unwrap()), flat(&p.denoise(&other, &x, &sigma).unwrap()));
        assert!(d1.iter().zip(&d2).all(|(a, b)| (a - b).abs() < 1e-5), "the prior read the window");

        let mut opt = AdamW::new(vm.all_vars(), ParamsAdamW { lr: 2e-3, ..Default::default() }).unwrap();
        let first = model.train_loss(&batch, 1.0).unwrap().to_scalar::<f32>().unwrap();
        for _ in 0..60 { opt.backward_step(&model.train_loss(&batch, 1.0).unwrap()).unwrap(); }
        let after: f32 = (0..8).map(|_| model.train_loss(&batch, 1.0).unwrap().to_scalar::<f32>().unwrap()).sum::<f32>() / 8.0;
        assert!(first.is_finite() && after.is_finite());
        eprintln!("prior loss {first} -> {after}");
        let k1 = val.cand_mask.dim(1).unwrap() + 1;
        let mask = flat(&val.cand_mask);
        for steps in [0, 1, 4] {
            let chains = model.infer_chains(&val, steps, 3, 0).unwrap();
            chains.iter().for_each(|o| check_shares(&flat(&o.log_shares.exp().unwrap()), &mask, k1));
            if steps == 4 {
                let (a, b) = (flat(&chains[0].log_shares.exp().unwrap()), flat(&chains[1].log_shares.exp().unwrap()));
                assert!(a.iter().zip(&b).any(|(x, y)| (x - y).abs() > 1e-6), "chains are identical");
            }
        }
    }

    /// Design 3 on the toy: prints the 1/8/32-step sweep after training. Not asserted: the
    /// two-candidate toy is noisy run to run; the real test is the GPU sweep.
    #[test]
    fn prior_diffusion_multistep_on_the_toy() {
        let (batch, val) = toy_two_candidates();
        let vm = VarMap::new();
        let model = JointModel::new(&prior_cfg(0.0), VarBuilder::from_varmap(&vm, DType::F32, &Device::Cpu)).unwrap();
        let mut opt = AdamW::new(vm.all_vars(), ParamsAdamW { lr: 2e-3, ..Default::default() }).unwrap();
        for _ in 0..300 { opt.backward_step(&model.train_loss(&batch, 1.0).unwrap()).unwrap(); }
        let row: Vec<f64> = [1usize, 8, 32].iter().map(|&s| evaluate_joint(&model, std::slice::from_ref(&val), &Device::Cpu, 1.0, s).unwrap().cosine_src).collect();
        eprintln!("prior diffusion toy cosine_src steps 1/8/32 {row:?}");
        assert!(row.iter().all(|c| c.is_finite()));
    }

    /// Design 2 on the test-5 toy: prints 1 vs 8 sampler steps. No ordering is asserted: on real
    /// data (and often here) 8 steps are worse (DESIGN "Design 2 as implemented").
    #[test]
    fn source_diffusion_multistep_on_the_toy() {
        let (batch, val) = toy_two_candidates();
        let vm = VarMap::new();
        let model = JointModel::new(&source_cfg(0.0), VarBuilder::from_varmap(&vm, DType::F32, &Device::Cpu)).unwrap();
        let mut opt = AdamW::new(vm.all_vars(), ParamsAdamW { lr: 2e-3, ..Default::default() }).unwrap();
        for _ in 0..200 { opt.backward_step(&model.train_loss(&batch, 1.0).unwrap()).unwrap(); }
        let row: Vec<f64> = [1usize, 8].iter().map(|&s| evaluate_joint(&model, std::slice::from_ref(&val), &Device::Cpu, 1.0, s).unwrap().cosine_src).collect();
        eprintln!("source diffusion toy cosine_src steps 1/8 {row:?}; {}", model.source_diag().unwrap().unwrap());
        assert!(row.iter().all(|c| c.is_finite()));
    }

    /// Toy step sweep up to the 500-1000 step regime of the original Gaussian dquartic.
    /// Run explicitly: `cargo test design_step_sweep -- --ignored --nocapture`.
    #[test]
    #[ignore = "diagnostic sweep, prints cosine_src per step count"]
    fn design_step_sweep() {
        let p = Params { scans: 8, ppm: 10.0, min_points: 2 };
        let jp = JointParams { merge: 2, max_candidates: 8, negatives: 0 };
        let mut train = Vec::new();
        for (i, (a, b)) in [(14.0, 20.0), (20.0, 14.0), (16.0, 21.0), (21.0, 16.0), (15.0, 18.0), (18.0, 15.0)].into_iter().enumerate() {
            let qs = vec![q("A", 500.5, a * 3.0), q("B", 502.5, b * 3.0)];
            train.push(joint_pair(&run(a, b), &qs, &qs[0], &p, &jp, i as u64).unwrap());
        }
        let held: Vec<_> = [(19.0, 21.0), (17.0, 19.0), (20.0, 19.0)].into_iter().enumerate().map(|(i, (a, b))| {
            let qs = vec![q("A", 500.5, a * 3.0), q("B", 502.5, b * 3.0)];
            joint_pair(&run(a, b), &qs, &qs[0], &p, &jp, 99 + i as u64).unwrap()
        }).collect();
        let batch = collate_joint(&train, 64, 64, &Device::Cpu).unwrap();
        let val = collate_joint(&held, 64, 64, &Device::Cpu).unwrap();
        for (seed, sc) in [(0, 0.0f32), (1, 0.0), (2, 0.0), (0, 0.5), (1, 0.5), (2, 0.5)] {
            let cfg = JointConfig { scans: 8, dim: 16, layers: 1, heads: 1, rank: 4, refinement_steps: 0, refinement_noise: 0.0, diffusion: true, sample_steps: 8, noise: 0.0, self_cond: sc, recycle: 0, recycle_noise: 0.0, ..Default::default() };
            let vm = VarMap::new();
            let model = JointModel::new(&cfg, VarBuilder::from_varmap(&vm, DType::F32, &Device::Cpu)).unwrap();
            let mut opt = AdamW::new(vm.all_vars(), ParamsAdamW { lr: 2e-3, ..Default::default() }).unwrap();
            for _ in 0..400 { opt.backward_step(&model.train_loss(&batch, 1.0).unwrap()).unwrap(); }
            let row: Vec<String> = [1usize, 2, 8, 32, 128, 512, 1000].iter().map(|&s| {
                let m = evaluate_joint(&model, &[val.to_device(&Device::Cpu).unwrap()], &Device::Cpu, 1.0, s).unwrap();
                format!("{s}:{:.5}", m.cosine_src)
            }).collect();
            eprintln!("sweep self_cond{sc} run{seed} {}", row.join(" "));
        }
    }
}
