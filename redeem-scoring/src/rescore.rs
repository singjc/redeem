use crate::io::pin::Pin;
use crate::learn::folds::{HashMix, HashedFolds};
use crate::learn::learner::Learner;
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
}
impl Default for RescoreConfig {
    fn default() -> Self {
        Self {
            selection_fdr: 0.01,
            iterations: 10,
            seed: 1,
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

fn q_for_selection(scores: &[f32], target: &[bool]) -> Vec<f64> {
    let s: Vec<f64> = scores.iter().map(|&x| f64::from(x)).collect();
    tdc_q(&s, &target.iter().map(|&x| !x).collect::<Vec<_>>(), false)
}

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
    // The first round trains the targets the initial direction accepts, as Percolator does;
    // with too few of them it trains every target.
    let initial_q = q_for_selection(&initial_scores, &target);
    let accepted = target
        .iter()
        .zip(&initial_q)
        .filter(|&(&t, &q)| t && q <= cfg.selection_fdr)
        .count();
    let sample = PinSample {
        x,
        nf,
        target: target.clone(),
        meta: pin
            .meta
            .iter()
            .map(|m| (m.scan ^ (u64::from(m.file) << 32), m.sequence))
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
    let seeds = Seeds {
        root: cfg.seed,
        scheme: SeedScheme::Percolator,
    };
    let folds = HashedFolds {
        k: crate::FOLDS,
        seed: seeds.of(Purpose::Folds),
        mix: HashMix::Splitmix,
    };
    let fitted = train(
        learner,
        std::slice::from_ref(&sample),
        folds,
        &sched,
        &seeds,
    )
    .map_err(|e| e.to_string())?;
    let rows: Vec<&[f32]> = (0..n).map(|i| sample.row(i)).collect();
    let units: Vec<u64> = (0..n).map(|i| sample.unit(i)).collect();
    let mut score: Vec<f32> = fitted
        .score(learner, &units, &rows)
        .into_iter()
        .enumerate()
        .map(|(i, s)| s.unwrap_or(initial_scores[i]))
        .collect();
    // Each fold's model scores on its own scale; put the folds on one scale as Percolator
    // does: the fold's score at the selection FDR goes to 0 and its median decoy to -1.
    for f in 0..folds.k {
        let at: Vec<usize> = (0..n).filter(|&i| folds.fold_of(units[i]) == f).collect();
        let s: Vec<f64> = at.iter().map(|&i| f64::from(score[i])).collect();
        let d: Vec<bool> = at.iter().map(|&i| !target[i]).collect();
        let (sub, scale) = normalize_fold_scores(&s, &d, cfg.selection_fdr);
        if scale > 0.0 {
            for &i in &at {
                score[i] = ((f64::from(score[i]) - sub) / scale) as f32;
            }
        }
    }
    let raw: Vec<f64> = score.iter().map(|&s| f64::from(s)).collect();
    let winners = tdc_winners(&pin.meta, &raw, |i| pin.text(i).map(|t| t.psm_id))?;
    let mut winner = vec![false; n];
    for i in winners {
        winner[i] = true;
    }
    let mut q = vec![1.0; n];
    let win_indices: Vec<usize> = (0..n).filter(|&i| winner[i]).collect();
    let compact_scores: Vec<f64> = win_indices.iter().map(|&i| raw[i]).collect();
    let compact_decoys: Vec<bool> = win_indices.iter().map(|&i| !target[i]).collect();
    let compact_q = tdc_q(&compact_scores, &compact_decoys, false);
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
