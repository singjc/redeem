use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use super::*;
use crate::learn::folds::HashMix;
use crate::learn::seed::SeedScheme;

const FOLDS: HashedFolds = HashedFolds {
    k: 3,
    seed: 5,
    mix: HashMix::Splitmix,
};

/// With a zero root, the DIA scheme gives fold `f` of round `r` the seed `r << 8 ^ f`, so the
/// stub learner can tell which fit it is.
const SEEDS: Seeds = Seeds {
    root: 0,
    scheme: SeedScheme::DiaV1,
};

fn fold_round(seed: u64) -> (usize, usize) {
    ((seed & 0xff) as usize, (seed >> 8) as usize)
}

struct Seen {
    seed: u64,
    groups: Vec<u32>,
    labels: Vec<bool>,
    warm: Option<f32>,
}

/// A learner whose model is the mean of feature 0 over its positive rows and whose score is
/// feature 0 minus that mean; it fails the fits `fail(fold, round)` with a constant score and
/// counts the rows it scores.
struct Stub {
    fail: fn(usize, usize) -> bool,
    seen: Mutex<Vec<Seen>>,
    scored: AtomicUsize,
}

impl Stub {
    fn new(fail: fn(usize, usize) -> bool) -> Stub {
        Stub {
            fail,
            seen: Mutex::new(Vec::new()),
            scored: AtomicUsize::new(0),
        }
    }
}

impl Learner for Stub {
    type Model = f32;

    fn name(&self) -> &'static str {
        "stub"
    }

    fn fit<S: Sample>(
        &self,
        view: &TrainView<'_, S>,
        warm: Option<&f32>,
        seed: u64,
    ) -> Result<f32, FitError> {
        let (mut groups, mut labels) = (Vec::new(), Vec::new());
        let (mut sum, mut pos) = (0.0f32, 0usize);
        view.for_each(|row, label, group| {
            groups.push(group);
            labels.push(label);
            if label {
                sum += row[0];
                pos += 1;
            }
        });
        self.seen.lock().unwrap().push(Seen {
            seed,
            groups,
            labels,
            warm: warm.copied(),
        });
        let (fold, round) = fold_round(seed);
        if (self.fail)(fold, round) {
            return Err(FitError::ConstantScore);
        }
        Ok(sum / pos.max(1) as f32)
    }

    fn score(&self, model: &f32, rows: &RowsView<'_>, out: &mut [f32]) {
        self.scored.fetch_add(out.len(), Ordering::Relaxed);
        for (k, o) in out.iter_mut().enumerate() {
            *o = rows.row(k)[0] - model;
        }
    }
}

fn never(_: usize, _: usize) -> bool {
    false
}

fn no_q(_: &[f32], _: &[bool]) -> Vec<f64> {
    Vec::new()
}

fn sign_q(s: &[f32], _: &[bool]) -> Vec<f64> {
    s.iter()
        .map(|&v| if v >= 0.0 { 0.0 } else { 1.0 })
        .collect()
}

struct Data {
    x: Vec<f32>,
    unit: Vec<u64>,
    target: Vec<bool>,
    group: Vec<u32>,
}

fn data(n: usize, offset: f32) -> Data {
    Data {
        x: (0..n)
            .flat_map(|i| [((i * 37) % 101) as f32 * 0.01 + offset, 1.0])
            .collect(),
        unit: (0..n as u64).collect(),
        target: (0..n).map(|i| i % 3 != 0).collect(),
        group: (0..n as u32).collect(),
    }
}

impl Sample for Data {
    fn len(&self) -> usize {
        self.unit.len()
    }

    fn nf(&self) -> usize {
        2
    }

    fn row(&self, i: usize) -> &[f32] {
        &self.x[2 * i..2 * i + 2]
    }

    fn unit(&self, i: usize) -> u64 {
        self.unit[i]
    }

    fn is_target(&self, i: usize) -> bool {
        self.target[i]
    }

    fn group(&self, i: usize) -> u32 {
        self.group[i]
    }
}

impl Data {
    fn refs(&self) -> Vec<&[f32]> {
        self.x.chunks(2).collect()
    }
}

fn round(select: Select, warm: bool) -> Round {
    Round { select, warm }
}

fn schedule<'a>(
    rounds: Vec<Round>,
    on_failure: OnFailure,
    q: &'a QFn,
    names: &'a [String],
) -> Schedule<'a> {
    Schedule {
        task: "test",
        rounds,
        on_failure,
        q,
        feature_names: names,
        held: true,
        min_positives: 0,
        reject_constant: false,
        on_round: None,
        initial_q: None,
    }
}

fn one_round(d: &Data) -> Fitted<f32> {
    let names: Vec<String> = Vec::new();
    let sched = schedule(
        vec![round(Select::AllTargets, false)],
        OnFailure::ReportFold,
        &sign_q,
        &names,
    );
    train(
        &Stub::new(never),
        std::slice::from_ref(d),
        FOLDS,
        &sched,
        &SEEDS,
    )
    .unwrap()
}

#[test]
fn each_fit_sees_only_rows_outside_its_fold() {
    let d = data(300, 0.0);
    let stub = Stub::new(never);
    let names: Vec<String> = Vec::new();
    let sched = schedule(
        vec![round(Select::AllTargets, false)],
        OnFailure::ReportFold,
        &no_q,
        &names,
    );
    let fitted = train(&stub, std::slice::from_ref(&d), FOLDS, &sched, &SEEDS).unwrap();
    let seen = stub.seen.lock().unwrap();
    assert_eq!(seen.len(), 3);
    assert_eq!(fitted.records.len(), 3);
    for s in seen.iter() {
        let (fold, _) = fold_round(s.seed);
        let want = (0..300u64).filter(|&i| FOLDS.fold_of(i) != fold).count();
        assert!(want > 0);
        assert_eq!(s.groups.len(), want);
        assert!(s
            .groups
            .iter()
            .all(|&g| FOLDS.fold_of(u64::from(g)) != fold));
        assert!(s
            .labels
            .iter()
            .zip(&s.groups)
            .all(|(&l, &g)| l == d.target[g as usize]));
    }
}

#[test]
fn members_average_in_member_order() {
    let ds = [data(300, 0.0), data(300, 0.37), data(300, 1.1)];
    let members: &[Data] = &ds;
    let stub = Stub::new(never);
    let names: Vec<String> = Vec::new();
    let mut sched = schedule(
        vec![round(Select::AllTargets, false)],
        OnFailure::ReportFold,
        &no_q,
        &names,
    );
    sched.held = false;
    let fitted = train(&stub, members, FOLDS, &sched, &SEEDS).unwrap();
    assert!(fitted.held.is_none());
    let rows = ds[0].refs();
    let got = fitted.score(&stub, &ds[0].unit, &rows);
    for (i, g) in got.iter().enumerate() {
        let m = &fitted.models[FOLDS.fold_of(i as u64)];
        assert_eq!(m.len(), 3);
        assert!(m[0] != m[1] && m[1] != m[2]);
        let s: Vec<f32> = m.iter().map(|mean| rows[i][0] - mean).collect();
        let want = ((s[0] + s[1]) + s[2]) / 3.0;
        assert_eq!(g.map(f32::to_bits), Some(want.to_bits()));
    }
}

#[test]
fn fold_with_all_members_failed_scores_none() {
    for n_members in [1usize, 2] {
        let ds: Vec<Data> = (0..n_members).map(|m| data(300, m as f32)).collect();
        let members: &[Data] = &ds;
        let stub = Stub::new(|fold, _| fold == 1);
        let names: Vec<String> = Vec::new();
        let mut sched = schedule(
            vec![round(Select::AllTargets, false)],
            OnFailure::ReportFold,
            &no_q,
            &names,
        );
        sched.held = n_members == 1;
        let fitted = train(&stub, members, FOLDS, &sched, &SEEDS).unwrap();
        let want = if n_members == 1 {
            "fold 1: constant score"
        } else {
            "member 0: fold 1: constant score; member 1: fold 1: constant score"
        };
        assert_eq!(fitted.failed, vec![want.to_string()]);
        let rows = ds[0].refs();
        let got = fitted.score(&stub, &ds[0].unit, &rows);
        for (i, g) in got.iter().enumerate() {
            assert_eq!(g.is_none(), FOLDS.fold_of(i as u64) == 1, "row {i}");
        }
        if n_members == 1 {
            let held = fitted.held.unwrap();
            for (i, h) in held.iter().enumerate() {
                assert_eq!(h.is_nan(), FOLDS.fold_of(i as u64) == 1, "row {i}");
            }
        }
    }
}

#[test]
fn targets_at_q_selects_from_previous_round() {
    let d = data(300, 0.0);
    let held0 = one_round(&d).held.unwrap();
    let stub = Stub::new(never);
    let names: Vec<String> = Vec::new();
    let rounds = vec![
        round(Select::AllTargets, false),
        round(Select::TargetsAtQ(0.5), false),
    ];
    let sched = schedule(rounds, OnFailure::StopKeepPrevious, &sign_q, &names);
    let fitted = train(&stub, std::slice::from_ref(&d), FOLDS, &sched, &SEEDS).unwrap();
    assert_eq!(fitted.rounds_done, 2);
    let seen = stub.seen.lock().unwrap();
    let second: Vec<&Seen> = seen.iter().filter(|s| fold_round(s.seed).1 == 1).collect();
    assert_eq!(second.len(), 3);
    for s in second {
        let fold = fold_round(s.seed).0;
        let outside: Vec<usize> = (0..300)
            .filter(|&i| FOLDS.fold_of(i as u64) != fold)
            .collect();
        let want: Vec<u32> = outside
            .iter()
            .filter(|&&i| !d.target[i] || held0[i] >= 0.0)
            .map(|&i| i as u32)
            .collect();
        assert!(want.len() < outside.len(), "some targets are left out");
        assert_eq!(s.groups, want);
        assert!(s
            .labels
            .iter()
            .zip(&s.groups)
            .all(|(&l, &g)| l == d.target[g as usize]));
    }
}

#[test]
fn warm_start_passes_previous_fold_model() {
    let d = data(300, 0.0);
    let models0 = one_round(&d).models;
    let stub = Stub::new(never);
    let names: Vec<String> = Vec::new();
    let rounds = vec![
        round(Select::AllTargets, false),
        round(Select::AllTargets, true),
    ];
    let sched = schedule(rounds, OnFailure::StopKeepPrevious, &sign_q, &names);
    train(&stub, std::slice::from_ref(&d), FOLDS, &sched, &SEEDS).unwrap();
    let seen = stub.seen.lock().unwrap();
    assert_eq!(seen.len(), 6);
    for s in seen.iter() {
        let (fold, r) = fold_round(s.seed);
        let want = (r == 1).then(|| models0[fold][0]);
        assert_eq!(s.warm.map(f32::to_bits), want.map(f32::to_bits));
    }
}

#[test]
fn stop_keep_previous_returns_last_good_round() {
    let d = data(300, 0.0);
    let first = one_round(&d);
    let names: Vec<String> = Vec::new();
    let rounds = || {
        vec![
            round(Select::AllTargets, false),
            round(Select::AllTargets, true),
        ]
    };
    let sched = schedule(rounds(), OnFailure::StopKeepPrevious, &sign_q, &names);
    let stub = Stub::new(|_, r| r == 1);
    let fitted = train(&stub, std::slice::from_ref(&d), FOLDS, &sched, &SEEDS).unwrap();
    assert_eq!(fitted.rounds_done, 1);
    assert_eq!(fitted.held, first.held);
    assert_eq!(fitted.models, first.models);
    assert_eq!(fitted.failed.len(), 3);
    let sched = schedule(rounds(), OnFailure::StopKeepPrevious, &sign_q, &names);
    let stub = Stub::new(|_, r| r == 0);
    let fitted = train(&stub, std::slice::from_ref(&d), FOLDS, &sched, &SEEDS).unwrap();
    assert_eq!(fitted.rounds_done, 0);
    assert!(fitted.held.is_none());
    assert!(fitted.models.iter().all(Vec::is_empty));
    assert_eq!(fitted.failed.len(), 3);
}

#[test]
fn error_rule_fails_on_a_fold_without_a_model() {
    let d = data(300, 0.0);
    let names: Vec<String> = Vec::new();
    let sched = schedule(
        vec![round(Select::AllTargets, false)],
        OnFailure::Error,
        &no_q,
        &names,
    );
    let got = train(
        &Stub::new(|f, _| f == 2),
        std::slice::from_ref(&d),
        FOLDS,
        &sched,
        &SEEDS,
    );
    assert!(matches!(got, Err(TrainError::FoldFailed(e)) if e == "fold 2: constant score"));
}

#[test]
fn no_held_scores_when_not_asked() {
    let d = data(300, 0.0);
    let names: Vec<String> = Vec::new();
    let mut sched = schedule(
        vec![round(Select::AllTargets, false)],
        OnFailure::ReportFold,
        &no_q,
        &names,
    );
    sched.held = false;
    let stub = Stub::new(never);
    let fitted = train(&stub, std::slice::from_ref(&d), FOLDS, &sched, &SEEDS).unwrap();
    assert!(fitted.held.is_none());
    assert_eq!(stub.scored.load(Ordering::Relaxed), 0);
    assert!(fitted.models.iter().all(|m| m.len() == 1));
    sched.held = true;
    let stub = Stub::new(never);
    let fitted = train(&stub, std::slice::from_ref(&d), FOLDS, &sched, &SEEDS).unwrap();
    assert_eq!(fitted.held.map(|h| h.len()), Some(300));
    assert_eq!(stub.scored.load(Ordering::Relaxed), 300);
}

#[test]
fn rounds_need_held() {
    let d = data(30, 0.0);
    let names: Vec<String> = Vec::new();
    let rounds = vec![
        round(Select::AllTargets, false),
        round(Select::TargetsAtQ(0.5), true),
    ];
    let mut sched = schedule(rounds, OnFailure::StopKeepPrevious, &sign_q, &names);
    sched.held = false;
    let got = train(
        &Stub::new(never),
        std::slice::from_ref(&d),
        FOLDS,
        &sched,
        &SEEDS,
    );
    assert!(matches!(got, Err(TrainError::RoundsNeedHeld)));
}

#[test]
fn held_needs_one_member() {
    let names: Vec<String> = Vec::new();
    let mut sched = schedule(
        vec![round(Select::AllTargets, false)],
        OnFailure::ReportFold,
        &no_q,
        &names,
    );
    sched.held = true;
    let two = [data(30, 0.0), data(30, 1.0)];
    let got = train(&Stub::new(never), &two, FOLDS, &sched, &SEEDS);
    assert!(matches!(got, Err(TrainError::HeldNeedsOneMember)));
}

#[test]
fn no_members_is_an_error() {
    let names: Vec<String> = Vec::new();
    let mut sched = schedule(
        vec![round(Select::AllTargets, false)],
        OnFailure::ReportFold,
        &no_q,
        &names,
    );
    sched.held = false;
    let none: [Data; 0] = [];
    let got = train(&Stub::new(never), &none, FOLDS, &sched, &SEEDS);
    assert!(matches!(got, Err(TrainError::NoMembers)));
}

#[test]
fn rounds_need_one_member() {
    let ds = [data(30, 0.0), data(30, 1.0)];
    let members: &[Data] = &ds;
    let names: Vec<String> = Vec::new();
    let rounds = vec![
        round(Select::AllTargets, false),
        round(Select::TargetsAtQ(0.5), true),
    ];
    let sched = schedule(rounds, OnFailure::ReportFold, &sign_q, &names);
    let got = train(&Stub::new(never), members, FOLDS, &sched, &SEEDS);
    assert!(matches!(got, Err(TrainError::RoundsNeedOneMember)));
}

#[test]
fn same_bytes_at_one_and_many_threads() {
    let ds = [data(20_000, 0.0), data(20_000, 0.37), data(20_000, 1.1)];
    let members: &[Data] = &ds;
    let rows = ds[0].refs();
    let names: Vec<String> = Vec::new();
    let mut sched = schedule(
        vec![round(Select::AllTargets, false)],
        OnFailure::ReportFold,
        &no_q,
        &names,
    );
    sched.held = false;
    let run = |threads: usize| -> Vec<Option<u32>> {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| {
            let stub = Stub::new(never);
            let fitted = train(&stub, members, FOLDS, &sched, &SEEDS).unwrap();
            fitted
                .score(&stub, &ds[0].unit, &rows)
                .into_iter()
                .map(|s| s.map(f32::to_bits))
                .collect()
        })
    };
    let one = run(1);
    assert!(one.iter().all(Option::is_some));
    assert_eq!(one, run(8));
}

#[test]
fn rounds_need_stop() {
    let d = data(30, 0.0);
    let names: Vec<String> = Vec::new();
    let rounds = vec![
        round(Select::AllTargets, false),
        round(Select::TargetsAtQ(0.5), true),
    ];
    let sched = schedule(rounds, OnFailure::ReportFold, &sign_q, &names);
    let got = train(
        &Stub::new(never),
        std::slice::from_ref(&d),
        FOLDS,
        &sched,
        &SEEDS,
    );
    assert!(matches!(got, Err(TrainError::RoundsNeedStop)));
}

#[test]
fn a_short_q_function_is_an_error() {
    let d = data(30, 0.0);
    let names: Vec<String> = Vec::new();
    let rounds = vec![
        round(Select::AllTargets, false),
        round(Select::TargetsAtQ(0.5), true),
    ];
    let sched = schedule(rounds, OnFailure::StopKeepPrevious, &no_q, &names);
    let got = train(
        &Stub::new(never),
        std::slice::from_ref(&d),
        FOLDS,
        &sched,
        &SEEDS,
    );
    assert!(matches!(got, Err(TrainError::QLength { rows: 30, got: 0 })));
}

#[test]
fn min_positives_fail_before_fit() {
    let d = data(300, 0.0);
    let names: Vec<String> = Vec::new();
    let mut sched = schedule(
        vec![round(Select::AllTargets, false)],
        OnFailure::ReportFold,
        &no_q,
        &names,
    );
    sched.min_positives = 1000;
    let stub = Stub::new(never);
    let fitted = train(&stub, std::slice::from_ref(&d), FOLDS, &sched, &SEEDS).unwrap();
    assert!(
        stub.seen.lock().unwrap().is_empty(),
        "the learner never runs"
    );
    let want: Vec<String> = (0..3)
        .map(|f| {
            let pos = (0..300)
                .filter(|&i| FOLDS.fold_of(i as u64) != f && d.target[i])
                .count();
            format!("fold {f}: {pos} positives < 1000")
        })
        .collect();
    assert_eq!(fitted.failed, want);
    assert_eq!(fitted.records.len(), 3);
    assert!(fitted.records.iter().all(|r| r.positives < 1000));
}

#[test]
fn constant_held_fold_fails() {
    let mut d = data(300, 0.0);
    for i in 0..300 {
        if FOLDS.fold_of(i as u64) == 1 {
            d.x[2 * i] = 0.5;
        }
    }
    let names: Vec<String> = Vec::new();
    let mut sched = schedule(
        vec![round(Select::AllTargets, false)],
        OnFailure::ReportFold,
        &no_q,
        &names,
    );
    sched.reject_constant = true;
    let fitted = train(
        &Stub::new(|f, _| f == 2),
        std::slice::from_ref(&d),
        FOLDS,
        &sched,
        &SEEDS,
    )
    .unwrap();
    assert_eq!(
        fitted.failed,
        ["fold 1: constant score", "fold 2: constant score"]
    );
    assert!(fitted.models[1].is_empty() && fitted.models[2].is_empty());
    assert_eq!(fitted.models[0].len(), 1);
    let held = fitted.held.unwrap();
    for (i, h) in held.iter().enumerate() {
        assert_eq!(h.is_nan(), FOLDS.fold_of(i as u64) != 0, "row {i}");
    }
    sched.reject_constant = false;
    let fitted = train(
        &Stub::new(never),
        std::slice::from_ref(&d),
        FOLDS,
        &sched,
        &SEEDS,
    )
    .unwrap();
    assert!(fitted.failed.is_empty(), "the check is off");
}

#[test]
fn on_round_sees_each_round() {
    let d = data(300, 0.0);
    let names: Vec<String> = Vec::new();
    let seen = Mutex::new(Vec::new());
    let report = |r: &RoundReport<'_>| {
        let entry = (
            r.round,
            r.held.map(<[f32]>::len),
            r.q.map(<[f64]>::len),
            r.failed.len(),
        );
        seen.lock().unwrap().push(entry);
    };
    let rounds = || {
        vec![
            round(Select::AllTargets, false),
            round(Select::TargetsAtQ(0.5), true),
        ]
    };
    let mut sched = schedule(rounds(), OnFailure::StopKeepPrevious, &sign_q, &names);
    sched.on_round = Some(&report);
    let fitted = train(
        &Stub::new(never),
        std::slice::from_ref(&d),
        FOLDS,
        &sched,
        &SEEDS,
    )
    .unwrap();
    assert_eq!(fitted.rounds_done, 2);
    assert_eq!(
        *seen.lock().unwrap(),
        [(0, Some(300), Some(300), 0), (1, Some(300), Some(300), 0)]
    );
    seen.lock().unwrap().clear();
    let stub = Stub::new(|_, r| r == 1);
    let fitted = train(&stub, std::slice::from_ref(&d), FOLDS, &sched, &SEEDS).unwrap();
    assert_eq!(fitted.rounds_done, 1);
    assert_eq!(
        *seen.lock().unwrap(),
        [(0, Some(300), Some(300), 0), (1, Some(300), None, 3)],
        "a round that stops the training has no q-values"
    );
}

#[test]
fn constant_needs_held() {
    let d = data(30, 0.0);
    let names: Vec<String> = Vec::new();
    let mut sched = schedule(
        vec![round(Select::AllTargets, false)],
        OnFailure::ReportFold,
        &no_q,
        &names,
    );
    sched.held = false;
    sched.reject_constant = true;
    let got = train(
        &Stub::new(never),
        std::slice::from_ref(&d),
        FOLDS,
        &sched,
        &SEEDS,
    );
    assert!(matches!(got, Err(TrainError::ConstantNeedsHeld)));
}
