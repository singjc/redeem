//! Antitone PEP fits of k-decoy walks: pooled-adjacent-violators fits of the k-scaled decoy
//! rate and of the counted decoy rate per target as the score falls, and the logit shift that
//! recalibrates such a PEP within a stratum.

use crate::learn::kdecoy::{by_role, Role};

/// The log-odds of `p`, clamped to [1e-9, 1 - 1e-9].
pub fn logit(p: f64) -> f64 {
    let p = p.clamp(1e-9, 1.0 - 1e-9);
    (p / (1.0 - p)).ln()
}

/// The logistic function.
pub fn sigmoid(z: f64) -> f64 {
    1.0 / (1.0 + (-z).exp())
}

/// The logit shift `b` at which the decoy logits' expected wrong-peak weight balances the
/// target logits', with decoys at ratio `k` to targets: the root of the balance found by 60
/// bisection steps in [-30, 30]; 0 when either set is empty.
pub fn logit_shift(targets: &[f64], decoys: &[f64], k: f64) -> f64 {
    if targets.is_empty() || decoys.is_empty() {
        return 0.0;
    }
    let score = |b: f64| {
        let term = |z: f64| {
            let pep = sigmoid(z + b);
            let p = k * pep / (k * pep + 1.0);
            (p, 1.0 - pep)
        };
        let up: f64 = decoys
            .iter()
            .map(|&z| {
                let (p, w) = term(z);
                (1.0 - p) * w
            })
            .sum();
        let down: f64 = targets
            .iter()
            .map(|&z| {
                let (p, w) = term(z);
                p * w
            })
            .sum();
        up - down
    };
    let (mut lo, mut hi) = (-30.0, 30.0);
    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        if score(mid) > 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// The two antitone PEP fits of a fold: k-scaled decoys per target and counted decoys per
/// target, as functions of the score.
#[derive(Debug, Clone, Default)]
pub struct PepSteps {
    wrong_peak: Antitone,
    identity: Antitone,
}

impl PepSteps {
    pub fn of(&self, s: f32) -> (f64, f64) {
        (self.wrong_peak.of(s), self.identity.of(s))
    }
}

/// A non-increasing step function of the score, 0 without steps.
#[derive(Debug, Clone, Default)]
pub struct Antitone {
    lo: Vec<f32>,
    rate: Vec<f64>,
}

impl Antitone {
    pub fn of(&self, s: f32) -> f64 {
        if self.rate.is_empty() {
            return 0.0;
        }
        let k = self.lo.partition_point(|&a| a <= s);
        self.rate[k.saturating_sub(1)]
    }
}

#[derive(Default)]
struct AntitoneFit {
    blocks: Vec<(f32, f64, f64)>,
}

impl AntitoneFit {
    fn push(&mut self, c: f32, t: f64, f: f64) {
        if t == 0.0 && f == 0.0 {
            return;
        }
        self.blocks.push((c, t, f));
        let rate = |t: f64, f: f64| if t > 0.0 { f / t } else { f64::INFINITY };
        while self.blocks.len() >= 2 {
            let n = self.blocks.len();
            let (_, ta, fa) = self.blocks[n - 2];
            let (_, tb, fb) = self.blocks[n - 1];
            if rate(tb, fb) <= rate(ta, fa) {
                break;
            }
            self.blocks.pop();
            let a = self.blocks.last_mut().expect("two blocks");
            a.1 += tb;
            a.2 += fb;
        }
    }

    fn finish(self) -> Antitone {
        let (lo, rate) = self
            .blocks
            .iter()
            .map(|&(c, t, f)| (c, if t > 0.0 { (f / t).min(1.0) } else { 1.0 }))
            .unzip();
        Antitone { lo, rate }
    }
}

/// Fits [`PepSteps`] over the visits of a score walk.
pub struct PepBuilder<const F: usize> {
    roles: [Role; F],
    k: f64,
    wrong_peak: AntitoneFit,
    identity: AntitoneFit,
}

impl<const F: usize> PepBuilder<F> {
    /// A fit over families with `totals` rows each and the given roles.
    pub fn new(totals: [usize; F], roles: [Role; F]) -> Self {
        let decoys = by_role(&roles, &totals, Role::Scaled);
        let targets = by_role(&roles, &totals, Role::Target);
        Self {
            roles,
            k: if targets > 0 && decoys > 0 {
                decoys as f64 / targets as f64
            } else {
                0.0
            },
            wrong_peak: AntitoneFit::default(),
            identity: AntitoneFit::default(),
        }
    }

    /// Visits score `c` with `at[f]` rows of family `f` at it.
    pub fn visit(&mut self, c: f32, at: [usize; F]) {
        if self.k <= 0.0 {
            return;
        }
        let t = by_role(&self.roles, &at, Role::Target) as f64;
        let d = by_role(&self.roles, &at, Role::Scaled) as f64 / self.k;
        self.wrong_peak.push(c, t, d);
        self.identity
            .push(c, t, by_role(&self.roles, &at, Role::Counted) as f64);
    }

    /// The two fits, none when no score was visited.
    pub fn finish(self) -> Option<PepSteps> {
        if self.wrong_peak.blocks.is_empty() {
            return None;
        }
        Some(PepSteps {
            wrong_peak: self.wrong_peak.finish(),
            identity: self.identity.finish(),
        })
    }
}
