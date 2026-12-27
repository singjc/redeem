use crate::io::pin::Pin;
use crate::learn::folds::{HashMix, HashedFolds};
use crate::learn::learner::Learner;
use crate::learn::sample::sample_hash;
use crate::learn::seed::{Purpose, SeedScheme, Seeds};
use crate::learn::train::{train, OnFailure, Round, Sample, Schedule, Select};
use crate::memory::normalize::stdv;
use crate::percolator::direction::init_direction;
use crate::percolator::merge::normalize_fold_scores;
use crate::stats::pep::pep_from_q;
use crate::stats::scores::tdc_winners;
use crate::stats::tdc::{descending_order, tdc_q};

#[derive(Debug, Clone, PartialEq)]
pub struct RescoreConfig {
    pub selection_fdr: f64,
    pub iterations: usize,
    pub seed: u64,
    /// Percolator-RESET (Freestone et al. 2024): half of the winning decoys train the model as
    /// the negatives, the other half estimate the FDR, each counting as two false targets.
    pub reset: bool,
}
impl Default for RescoreConfig {
    fn default() -> Self {
        Self {
            selection_fdr: 0.01,
            iterations: 10,
            seed: 1,
            reset: false,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Scored {
    pub score: Vec<f32>,
    pub q: Vec<f64>,
    pub pep: Vec<f64>,
}

struct PinSample {
    x: Vec<f32>,
    nf: usize,
    target: Vec<bool>,
    meta: Vec<(u64, u32)>,
}
impl Sample for PinSample {
    fn len(&self) -> usize {
        self.target.len()
    }
    fn nf(&self) -> usize {
        self.nf
    }
    fn row(&self, i: usize) -> &[f32] {
        &self.x[i * self.nf..(i + 1) * self.nf]
    }
    fn unit(&self, i: usize) -> u64 {
        self.meta[i].0
    }
    fn is_target(&self, i: usize) -> bool {
        self.target[i]
    }
    fn group(&self, i: usize) -> u32 {
        self.meta[i].1
    }
}

/// Target-decoy q-values with each decoy counting as `per_decoy` false targets.
fn scaled_q(scores: &[f32], target: &[bool], per_decoy: f64) -> Vec<f64> {
    let s: Vec<f64> = scores.iter().map(|&x| f64::from(x)).collect();
    let d: Vec<bool> = target.iter().map(|&x| !x).collect();
    tdc_q(&s, &d, false)
        .into_iter()
        .map(|q| (q * per_decoy).min(1.0))
        .collect()
}

/// Each fold's (offset, scale) that puts the folds on one scale, as Percolator does: the
/// fold's score at the selection FDR goes to 0 and its median decoy to -1.
fn fold_scales(score: &[f32], fold: &[usize], target: &[bool], fdr: f64) -> Vec<(f64, f64)> {
    (0..crate::FOLDS)
        .map(|f| {
            let at: Vec<usize> = (0..fold.len()).filter(|&i| fold[i] == f).collect();
            let s: Vec<f64> = at.iter().map(|&i| f64::from(score[i])).collect();
            let d: Vec<bool> = at.iter().map(|&i| !target[i]).collect();
            normalize_fold_scores(&s, &d, fdr)
        })
        .collect()
}

/// Puts every fold's scores on one scale, or leaves all of them raw when any fold cannot be
/// normalised (too few decoys for a scale), so raw and normalised scores never mix.
fn apply_scales(score: &mut [f32], fold: &[usize], scales: &[(f64, f64)]) {
    if !scales.iter().all(|&(_, scale)| scale > 0.0) {
        return;
    }
    for (x, &f) in score.iter_mut().zip(fold) {
        let (sub, scale) = scales[f];
        *x = ((f64::from(*x) - sub) / scale) as f32;
    }
}

#[cfg(test)]
#[test]
fn one_unscalable_fold_leaves_every_fold_raw() {
    let mut s = [1.0f32, 2.0, 3.0];
    apply_scales(&mut s, &[0, 1, 2], &[(1.0, 2.0), (0.0, 0.0), (1.0, 2.0)]);
    assert_eq!(s, [1.0, 2.0, 3.0]);
    apply_scales(&mut s, &[0, 1, 2], &[(1.0, 2.0), (0.0, 1.0), (1.0, 2.0)]);
    assert_eq!(s, [0.0, 2.0, 1.0]);
}

const RESET_SALT: u64 = 0x7265_7365_745f_7370;

pub fn rescore<L: Learner>(pin: &Pin, learner: &L, cfg: &RescoreConfig) -> Result<Scored, String> {
    let n = pin.rows.len();
    if pin.meta.len() != n {
        return Err("PIN metadata and feature rows differ in length".into());
    }
    if n == 0 {
        return Ok(Scored {
            score: Vec::new(),
            q: Vec::new(),
            pep: Vec::new(),
        });
    }
    let nf = pin.rows.nfeat();
    let mut x = vec![0.0f32; n * nf];
    pin.rows.for_each_block(|start, block| {
        x[start * nf..start * nf + block.len()].copy_from_slice(block)
    });
    let target: Vec<bool> = pin.meta.iter().map(|m| m.label > 0).collect();
    let norm = stdv(pin);
    let direction = init_direction(
        pin,
        &norm,
        &(0..n as u32).collect::<Vec<_>>(),
        cfg.selection_fdr,
        false,
    )?;
    let initial_scores: Vec<f32> = (0..n)
        .map(|i| {
            let row = &x[i * nf..(i + 1) * nf];
            (direction[nf]
                + row
                    .iter()
                    .enumerate()
                    .map(|(j, &v)| direction[j] * (f64::from(v) - norm.mean[j]) * norm.inv_sd[j])
                    .sum::<f64>()) as f32
        })
        .collect();
    let psm_id = |i: usize| pin.text(i).map(|t| t.psm_id);
    // RESET competes targets and decoys on the initial score before training, keeps only the
    // winners, and splits the winning decoys by peptide. Training sees targets and estimating
    // decoys as one pseudo-target class against the training decoys, so per training decoy
    // there are three null pseudo-targets (null targets plus estimating decoys).
    let (keep, train_decoy, per_decoy) = if cfg.reset {
        let initial: Vec<f64> = initial_scores.iter().map(|&s| f64::from(s)).collect();
        let mut keep = tdc_winners(&pin.meta, &initial, psm_id)?;
        keep.sort_unstable();
        let mut train_decoy = vec![false; n];
        for &i in &keep {
            train_decoy[i] = !target[i]
                && sample_hash(u64::from(pin.meta[i].sequence), cfg.seed ^ RESET_SALT) & 1 == 0;
        }
        (keep, train_decoy, 3.0)
    } else {
        ((0..n).collect(), vec![false; n], 1.0)
    };
    let pseudo: Vec<bool> = keep
        .iter()
        .map(|&i| target[i] || (cfg.reset && !train_decoy[i]))
        .collect();
    let seeds = Seeds {
        root: cfg.seed,
        scheme: SeedScheme::Percolator,
    };
    let folds = HashedFolds {
        k: crate::FOLDS,
        seed: seeds.of(Purpose::Folds),
        mix: HashMix::Splitmix,
    };
    // Group by precursor peptide so no peptide straddles folds, and fall back to spectra when one
    // peptide is too large to balance the folds, as the Percolator path does.
    let groups = crate::percolator::folds::fold_groups(&pin.meta);
    let units: Vec<u64> = if crate::percolator::folds::largest_unit(&groups) * 2 * crate::FOLDS > n
    {
        pin.meta
            .iter()
            .map(|m| m.scan ^ (u64::from(m.file) << 32))
            .collect()
    } else {
        groups.into_iter().map(u64::from).collect()
    };
    let all_fold: Vec<usize> = units.iter().map(|&u| folds.fold_of(u)).collect();
    let kept_fold: Vec<usize> = keep.iter().map(|&i| all_fold[i]).collect();
    // Selection reads the held-out scores of all folds at once, so they go on one scale first;
    // otherwise a fold whose model scores low can lose every selected target.
    let (fold, fdr) = (kept_fold.clone(), cfg.selection_fdr);
    let q_for_selection = move |s: &[f32], t: &[bool]| {
        let mut s = s.to_vec();
        let scales = fold_scales(&s, &fold, t, fdr);
        apply_scales(&mut s, &fold, &scales);
        scaled_q(&s, t, per_decoy)
    };
    // The first round trains the targets the initial direction accepts, as Percolator does;
    // with too few of them it trains every target.
    let kept_initial: Vec<f32> = keep.iter().map(|&i| initial_scores[i]).collect();
    let initial_q = scaled_q(&kept_initial, &pseudo, per_decoy);
    let accepted = pseudo
        .iter()
        .zip(&initial_q)
        .filter(|&(&t, &q)| t && q <= cfg.selection_fdr)
        .count();
    let (sample_x, all_x) = if keep.len() == n {
        (x, None)
    } else {
        let kept = keep
            .iter()
            .flat_map(|&i| x[i * nf..(i + 1) * nf].iter().copied())
            .collect();
        (kept, Some(x))
    };
    let sample = PinSample {
        x: sample_x,
        nf,
        target: pseudo.clone(),
        meta: keep
            .iter()
            .map(|&i| (units[i], pin.meta[i].sequence))
            .collect(),
    };
    let names = pin.feature_names.clone();
    let rounds = (0..cfg.iterations.max(1))
        .map(|i| Round {
            select: Select::TargetsAtQ(cfg.selection_fdr),
            warm: i > 0,
        })
        .collect();
    let sched = Schedule {
        task: "rescore",
        rounds,
        on_failure: OnFailure::StopKeepPrevious,
        q: &q_for_selection,
        feature_names: &names,
        held: true,
        min_positives: 0,
        reject_constant: false,
        on_round: None,
        initial_q: (accepted >= crate::FOLDS).then_some(initial_q.as_slice()),
    };
    let fitted = train(
        learner,
        std::slice::from_ref(&sample),
        folds,
        &sched,
        &seeds,
    )
    .map_err(|e| e.to_string())?;
    let rows: Vec<&[f32]> = (0..n)
        .map(|i| {
            all_x
                .as_ref()
                .map_or_else(|| sample.row(i), |x| &x[i * nf..(i + 1) * nf])
        })
        .collect();
    let mut score: Vec<f32> = fitted
        .score(learner, &units, &rows)
        .into_iter()
        .enumerate()
        .map(|(i, s)| s.unwrap_or(initial_scores[i]))
        .collect();
    // The scales come from the kept rows and their training labels only, so RESET's
    // estimating decoys stay unseen; they apply to every row.
    let kept_score: Vec<f32> = keep.iter().map(|&i| score[i]).collect();
    let scales = fold_scales(&kept_score, &kept_fold, &pseudo, cfg.selection_fdr);
    apply_scales(&mut score, &all_fold, &scales);
    let raw: Vec<f64> = score.iter().map(|&s| f64::from(s)).collect();
    // RESET keeps its pre-training winners and estimates the FDR from the estimating decoys
    // alone, each standing for two false targets; training decoys get q = 1.
    let win_indices: Vec<usize> = if cfg.reset {
        keep.iter().copied().filter(|&i| !train_decoy[i]).collect()
    } else {
        let mut w = tdc_winners(&pin.meta, &raw, psm_id)?;
        w.sort_unstable();
        w
    };
    let mut q = vec![1.0; n];
    let compact_scores: Vec<f32> = win_indices.iter().map(|&i| score[i]).collect();
    let compact_targets: Vec<bool> = win_indices.iter().map(|&i| target[i]).collect();
    let compact_q = scaled_q(
        &compact_scores,
        &compact_targets,
        if cfg.reset { 2.0 } else { 1.0 },
    );
    for (k, &i) in win_indices.iter().enumerate() {
        q[i] = compact_q[k];
    }
    let order = descending_order(&raw);
    let pep = pep_from_q(
        &order,
        &raw,
        &q,
        &target.iter().map(|&x| !x).collect::<Vec<_>>(),
    )
    .map_err(|e| e.to_string())?;
    Ok(Scored { score, q, pep })
}
