//! The cross-fitted training loop of every target-decoy learner: rounds that select their
//! positives from the previous round's held-out scores, an optional warm start from the same
//! fold's previous model, bagged members averaged per fold, and the task's rule for a fold
//! without a model.

use std::time::{Duration, Instant};

use rayon::prelude::*;

use crate::learn::cv::{cross_fit_with, score_held_with};
use crate::learn::folds::HashedFolds;
use crate::learn::learner::{FitError, Learner, RowsView, TrainView};
use crate::learn::record::{log_summary, FitRecord};
use crate::learn::seed::{Purpose, Seeds};

/// Rows per parallel scoring chunk.
const SCORE_BATCH: usize = 4096;

/// The q-values a schedule selects positives with: held-out scores and target flags in, one
/// q-value per row out.
pub type QFn = dyn Fn(&[f32], &[bool]) -> Vec<f64> + Sync;

/// The training rows of one member, read in place: per row its features, the unit that
/// decides its fold, whether it is a target, and its sampling group.
pub trait Sample: Sync {
    /// The number of rows.
    fn len(&self) -> usize;
    /// True when there is no row.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// The number of features a row.
    fn nf(&self) -> usize;
    /// The features of row `i`.
    fn row(&self, i: usize) -> &[f32];
    /// The unit of row `i`, which decides its fold.
    fn unit(&self, i: usize) -> u64;
    /// Whether row `i` is a target (otherwise a decoy).
    fn is_target(&self, i: usize) -> bool;
    /// The sampling group of row `i`.
    fn group(&self, i: usize) -> u32;
}

/// Which targets a round trains on as positives. Decoys are always negatives.
pub enum Select {
    /// Every target.
    AllTargets,
    /// Targets whose q-value from the previous round's held-out scores is at most the cut;
    /// every target in the first round. Targets not selected are left out of training.
    TargetsAtQ(f64),
}

/// One round of the schedule.
pub struct Round {
    pub select: Select,
    /// Continue each fold's fit from the same fold's model of the previous round; the first
    /// round has no previous model and always starts cold.
    pub warm: bool,
}

/// What a fold without a model means for the task.
pub enum OnFailure {
    /// The fold is reported and the live folds go on.
    ReportFold,
    /// Training stops and keeps the previous round (nothing in the first round).
    StopKeepPrevious,
    /// Training fails.
    Error,
}

/// The rounds of a task, its failure rule, its q-value function (of the held-out scores and
/// the target flags) and the feature names given to the learner.
pub struct Schedule<'a> {
    pub task: &'static str,
    pub rounds: Vec<Round>,
    pub on_failure: OnFailure,
    pub q: &'a QFn,
    pub feature_names: &'a [String],
    /// Compute held-out scores after each round; needs exactly one member.
    pub held: bool,
    /// A fit whose training rows hold fewer positives fails before the learner runs
    /// ([`FitError::TooFewPositives`]); 0 checks nothing.
    pub min_positives: usize,
    /// A fold whose held-out rows (more than one) all get the same score fails
    /// ([`FitError::ConstantScore`]); needs held-out scores.
    pub reject_constant: bool,
    /// Called once per round, after the round's failures are known and before the failure
    /// rule acts.
    pub on_round: Option<&'a (dyn Fn(&RoundReport<'_>) + Sync)>,
    /// The q-values a first round of [`Select::TargetsAtQ`] selects by; without them the
    /// first round trains every target.
    pub initial_q: Option<&'a [f64]>,
}

/// What a round left: its index, the held-out scores (when the schedule computes them), their
/// q-values (when the round does not stop the training), the failed folds' messages and the
/// round's wall time.
pub struct RoundReport<'r> {
    pub round: usize,
    pub held: Option<&'r [f32]>,
    pub q: Option<&'r [f64]>,
    pub failed: &'r [String],
    pub elapsed: Duration,
}

/// The result of training: the fold map, the models of each fold (members that fitted, in
/// member order), the failed folds' messages, the held-out scores of a single-member schedule
/// that asks for them (NaN for rows of a fold without a model), the rounds kept and the fit
/// records.
pub struct Fitted<M> {
    pub folds: HashedFolds,
    pub models: Vec<Vec<M>>,
    /// The failures of the last round that ran; under [`OnFailure::StopKeepPrevious`] that is
    /// the stopped round, while `models` and `held` are the previous round's.
    pub failed: Vec<String>,
    pub held: Option<Vec<f32>>,
    pub rounds_done: usize,
    pub records: Vec<FitRecord>,
}

/// Why training gave no result.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TrainError {
    /// No member was given.
    NoMembers,
    /// A schedule of several rounds was given several members.
    RoundsNeedOneMember,
    /// A schedule of several rounds does not compute the held-out scores its selection needs.
    RoundsNeedHeld,
    /// A schedule of several rounds goes on past a fold without a model
    /// ([`OnFailure::ReportFold`]); the next selection would read that fold's missing scores.
    RoundsNeedStop,
    /// The schedule's q function returned `got` q-values for `rows` rows.
    QLength { rows: usize, got: usize },
    /// A schedule computes held-out scores but was not given exactly one member.
    HeldNeedsOneMember,
    /// A schedule rejects constant held-out scores but does not compute them.
    ConstantNeedsHeld,
    /// A fold had no model and the schedule's rule is [`OnFailure::Error`].
    FoldFailed(String),
}

impl std::fmt::Display for TrainError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoMembers => write!(f, "training needs at least one member"),
            Self::RoundsNeedOneMember => write!(f, "a schedule of several rounds takes one member"),
            Self::RoundsNeedHeld => write!(f, "a schedule of several rounds needs held-out scores"),
            Self::RoundsNeedStop => {
                write!(
                    f,
                    "a schedule of several rounds must stop at a fold without a model"
                )
            }
            Self::QLength { rows, got } => {
                write!(f, "the q function gave {got} q-values for {rows} rows")
            }
            Self::HeldNeedsOneMember => write!(f, "held-out scores need exactly one member"),
            Self::ConstantNeedsHeld => {
                write!(
                    f,
                    "a schedule that rejects constant scores needs held-out scores"
                )
            }
            Self::FoldFailed(e) => write!(f, "{e}"),
        }
    }
}

/// The fits of one round by fold, members in order, each with its record.
type Fits<M> = Vec<Vec<(Result<M, FitError>, FitRecord)>>;

/// The models of each fold of a round and the round's held-out scores.
type Kept<M> = (Vec<Vec<M>>, Option<Vec<f32>>);

/// What every fit of a training run shares.
struct Job<'s, L: Learner, S: Sample> {
    learner: &'s L,
    members: &'s [S],
    fold_of: &'s [Vec<usize>],
    sched: &'s Schedule<'s>,
    seeds: &'s Seeds,
}

impl<L: Learner, S: Sample> Job<'_, L, S> {
    /// The fit of fold `f`, member `m`, round `round`, on the member's rows outside the fold:
    /// decoys, and targets that are `selected` (all of them without a selection).
    fn fit(
        &self,
        f: usize,
        m: usize,
        round: usize,
        selected: Option<&[bool]>,
        warm: Option<&L::Model>,
    ) -> (Result<L::Model, FitError>, FitRecord) {
        let view = TrainView::new(
            &self.members[m],
            &self.fold_of[m],
            f,
            selected,
            self.sched.feature_names,
        );
        let (rows, positives) = view.counts();
        let seed = self.seeds.of(Purpose::Fit {
            fold: f,
            round,
            member: m,
        });
        let start = Instant::now();
        let min = self.sched.min_positives;
        let fit = if positives < min {
            Err(FitError::TooFewPositives {
                pos: positives,
                min,
            })
        } else {
            self.learner.fit(&view, warm, seed)
        };
        let fit_ms = u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX);
        let features = view.nf();
        let record = FitRecord {
            task: self.sched.task,
            learner: self.learner.name(),
            fold: f,
            round,
            member: m,
            rows,
            positives,
            features,
            fit_ms,
            data_bytes: self.learner.data_bytes(rows, features),
        };
        (fit, record)
    }
}

/// The q-values of `held`, the held-out scores of `member`, by the schedule's q function.
fn round_q<S: Sample>(member: &S, held: &[f32], q: &QFn) -> Result<Vec<f64>, TrainError> {
    let target: Vec<bool> = (0..member.len()).map(|i| member.is_target(i)).collect();
    let q = q(held, &target);
    if q.len() != target.len() {
        return Err(TrainError::QLength {
            rows: target.len(),
            got: q.len(),
        });
    }
    Ok(q)
}

/// The targets of the single member selected by `select` from the previous round's q-values,
/// or `None` when every target trains.
fn selection<S: Sample>(select: &Select, q: Option<&[f64]>, members: &[S]) -> Option<Vec<bool>> {
    let (Select::TargetsAtQ(cut), Some(q), Some(m)) = (select, q, members.first()) else {
        return None;
    };
    Some(
        (0..m.len())
            .map(|i| m.is_target(i) && q[i] <= *cut)
            .collect(),
    )
}

/// The fits of one round sorted into the models of each fold and the messages of the folds
/// without a model, by fold; a fold that lost only some members is logged and averages the
/// others.
fn sort_fits<M>(
    task: &'static str,
    fits: Fits<M>,
    members: usize,
    records: &mut Vec<FitRecord>,
) -> (Vec<Vec<M>>, Vec<(usize, String)>) {
    let k = fits.len();
    let mut models: Vec<Vec<M>> = (0..k).map(|_| Vec::new()).collect();
    let mut errors: Vec<Vec<String>> = vec![Vec::new(); k];
    for (f, by_member) in fits.into_iter().enumerate() {
        for (m, (fit, record)) in by_member.into_iter().enumerate() {
            records.push(record);
            match fit {
                Ok(model) => models[f].push(model),
                Err(e) if members == 1 => errors[f].push(format!("fold {f}: {e}")),
                Err(e) => errors[f].push(format!("member {m}: fold {f}: {e}")),
            }
        }
    }
    let mut failed = Vec::new();
    for (f, e) in errors.into_iter().enumerate() {
        if e.is_empty() {
            continue;
        }
        if models[f].is_empty() {
            failed.push((f, e.join("; ")));
        } else {
            log::warn!(
                target: task,
                "fold {f}: {} of {members} classifier members failed, the fold averages the others ({})",
                e.len(),
                e.join("; ")
            );
        }
    }
    (models, failed)
}

/// Writes into `out` the mean of the scores of `models`: the first model's scores, plus each
/// further model's in order, divided by the model count (no division for one model).
fn mean_into<M>(models: &[M], out: &mut [f32], mut score: impl FnMut(&M, &mut [f32])) {
    let Some((first, rest)) = models.split_first() else {
        return;
    };
    score(first, out);
    if rest.is_empty() {
        return;
    }
    let mut tmp = vec![0.0f32; out.len()];
    for m in rest {
        score(m, &mut tmp);
        for (o, v) in out.iter_mut().zip(&tmp) {
            *o += v;
        }
    }
    let n = models.len() as f32;
    for o in out.iter_mut() {
        *o /= n;
    }
}

/// The score of each of the `n` rows (row `i` with unit `unit(i)` and features `row(i)`) by
/// its own fold's models, averaged over the members in member order; `None` for a row of a
/// fold without a model.
fn score_by_fold<'r, L: Learner>(
    learner: &L,
    folds: &HashedFolds,
    models: &[Vec<L::Model>],
    n: usize,
    unit: impl Fn(usize) -> u64,
    row: impl Fn(usize) -> &'r [f32],
) -> Vec<Option<f32>> {
    let mut out = vec![None; n];
    let live = |f: usize| models.get(f).is_some_and(|m| !m.is_empty());
    score_held_with(folds, n, unit, live, |f, at| {
        let fold_models = &models[f];
        let batch: Vec<&[f32]> = at.iter().map(|&i| row(i)).collect();
        let mut s = vec![0.0f32; at.len()];
        batch
            .par_chunks(SCORE_BATCH)
            .zip(s.par_chunks_mut(SCORE_BATCH))
            .for_each(|(b, o)| {
                let view = RowsView::Refs { rows: b };
                mean_into(fold_models, o, |m, dst| learner.score(m, &view, dst));
            });
        for (&i, v) in at.iter().zip(s) {
            out[i] = Some(v);
        }
    });
    out
}

/// Fails each fold with a model whose held-out rows (`fold_of[i]` for row `i`), more than one,
/// all have the same score in `held`: the fold loses its models, its rows' scores become NaN,
/// and its message joins `failed`, which stays in fold order.
fn reject_constant_folds<M>(
    held: &mut [f32],
    fold_of: &[usize],
    models: &mut [Vec<M>],
    failed: &mut Vec<(usize, String)>,
) {
    debug_assert_eq!(held.len(), fold_of.len());
    let k = models.len();
    let mut first: Vec<Option<f32>> = vec![None; k];
    let mut count = vec![0usize; k];
    let mut constant = vec![true; k];
    for (&s, &f) in held.iter().zip(fold_of) {
        count[f] += 1;
        match first[f] {
            None => first[f] = Some(s),
            Some(v) => constant[f] &= s == v,
        }
    }
    let checks = count.iter().zip(&constant);
    for (f, (fold_models, (&n, &same))) in models.iter_mut().zip(checks).enumerate() {
        if fold_models.is_empty() || n < 2 || !same {
            continue;
        }
        fold_models.clear();
        for (s, &g) in held.iter_mut().zip(fold_of) {
            if g == f {
                *s = f32::NAN;
            }
        }
        failed.push((f, format!("fold {f}: {}", FitError::ConstantScore)));
    }
    failed.sort_by_key(|&(f, _)| f);
}

/// The held-out score of every row of `member` by its own fold's models; NaN for the rows of
/// a fold without a model.
fn held_scores<L: Learner, S: Sample>(
    learner: &L,
    member: &S,
    folds: &HashedFolds,
    models: &[Vec<L::Model>],
) -> Vec<f32> {
    let unit = move |i: usize| member.unit(i);
    let row = move |i: usize| member.row(i);
    score_by_fold(learner, folds, models, member.len(), unit, row)
        .into_iter()
        .map(|s| s.unwrap_or(f32::NAN))
        .collect()
}

/// Trains `learner` on `members` over the folds `folds` by the schedule `sched`, with the fit
/// seeds `seeds.of(Purpose::Fit { fold, round, member })`.
///
/// The fit of fold `f` trains on the member's rows outside fold `f`. A failed fit is reported
/// as `fold {f}: {error}`, or `member {m}: fold {f}: {error}` with several members; a fold
/// without a model joins `failed`, and the schedule's [`OnFailure`] decides what follows.
pub fn train<L: Learner, S: Sample>(
    learner: &L,
    members: &[S],
    folds: HashedFolds,
    sched: &Schedule<'_>,
    seeds: &Seeds,
) -> Result<Fitted<L::Model>, TrainError> {
    if members.is_empty() {
        return Err(TrainError::NoMembers);
    }
    if sched.rounds.len() > 1 && members.len() > 1 {
        return Err(TrainError::RoundsNeedOneMember);
    }
    if sched.rounds.len() > 1 && matches!(sched.on_failure, OnFailure::ReportFold) {
        return Err(TrainError::RoundsNeedStop);
    }
    if sched.rounds.len() > 1 && !sched.held {
        return Err(TrainError::RoundsNeedHeld);
    }
    if sched.held && members.len() != 1 {
        return Err(TrainError::HeldNeedsOneMember);
    }
    if sched.reject_constant && !sched.held {
        return Err(TrainError::ConstantNeedsHeld);
    }
    let k = folds.k.max(1);
    let fold_of: Vec<Vec<usize>> = members
        .iter()
        .map(|m| (0..m.len()).map(|i| folds.fold_of(m.unit(i))).collect())
        .collect();
    let job = Job {
        learner,
        members,
        fold_of: &fold_of,
        sched,
        seeds,
    };
    let mut records = Vec::new();
    let mut last: Option<Kept<L::Model>> = None;
    let mut last_q: Option<Vec<f64>> = sched.initial_q.map(<[f64]>::to_vec);
    let mut failed = Vec::new();
    let mut rounds_done = 0;
    for (r, round) in sched.rounds.iter().enumerate() {
        let start = Instant::now();
        let selected = selection(&round.select, last_q.as_deref(), members);
        let warm = if round.warm {
            last.as_ref().map(|(m, _)| m.as_slice())
        } else {
            None
        };
        let fits = cross_fit_with(k, members.len(), |f, m| {
            let warm = warm.and_then(|w| w.get(f)).and_then(|fold| fold.get(m));
            job.fit(f, m, r, selected.as_deref(), warm)
        });
        let (mut models, mut by_fold) = sort_fits(sched.task, fits, members.len(), &mut records);
        let mut held = sched
            .held
            .then(|| held_scores(learner, &members[0], &folds, &models));
        if let (true, Some(h)) = (sched.reject_constant, held.as_mut()) {
            reject_constant_folds(h, &fold_of[0], &mut models, &mut by_fold);
        }
        let round_failed: Vec<String> = by_fold.into_iter().map(|(_, e)| e).collect();
        let reports = matches!(sched.on_failure, OnFailure::ReportFold);
        let stops = !round_failed.is_empty() && !reports;
        let next = sched.rounds.get(r + 1).map(|n| &n.select);
        let wanted = sched.on_round.is_some() || matches!(next, Some(Select::TargetsAtQ(_)));
        let q = match &held {
            Some(h) if wanted && !stops => Some(round_q(&members[0], h, sched.q)?),
            _ => None,
        };
        if let Some(report) = sched.on_round {
            report(&RoundReport {
                round: r,
                held: held.as_deref(),
                q: q.as_deref(),
                failed: &round_failed,
                elapsed: start.elapsed(),
            });
        }
        if !round_failed.is_empty() {
            match sched.on_failure {
                OnFailure::ReportFold => {}
                OnFailure::Error => return Err(TrainError::FoldFailed(round_failed.join("; "))),
                OnFailure::StopKeepPrevious => {
                    failed = round_failed;
                    break;
                }
            }
        }
        last = Some((models, held));
        last_q = q;
        failed = round_failed;
        rounds_done = r + 1;
    }
    log_summary(&records);
    let (models, held) = last.unwrap_or_else(|| ((0..k).map(|_| Vec::new()).collect(), None));
    Ok(Fitted {
        folds,
        models,
        failed,
        held,
        rounds_done,
        records,
    })
}

impl<M: Send + Sync> Fitted<M> {
    /// The score of each of `rows` (unit `unit[i]` for row `i`) by its own fold's models,
    /// averaged over the members in member order; `None` for a row of a fold without a model.
    pub fn score<L: Learner<Model = M>>(
        &self,
        learner: &L,
        unit: &[u64],
        rows: &[&[f32]],
    ) -> Vec<Option<f32>> {
        let (unit_of, row) = (|i: usize| unit[i], |i: usize| rows[i]);
        score_by_fold(learner, &self.folds, &self.models, rows.len(), unit_of, row)
    }
}

#[cfg(test)]
#[path = "train/tests/train.rs"]
mod tests;
