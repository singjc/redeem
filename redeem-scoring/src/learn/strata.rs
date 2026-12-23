//! Stratified k-decoy q-values: each stratum's walk shrinks its local estimate toward the
//! fold's global step function with an empirical-Bayes weight `kappa`, estimated by moments
//! from the strata's counts above the score where the global q first reaches a level.

use crate::learn::kdecoy::{by_role, Role};
use crate::learn::walk::Steps;

/// Shrinkage weight, in pseudo-targets, of the strata `(n, x)` (targets and k-scaled decoys
/// above the cut): a method-of-moments estimate of how much the strata's decoy rates vary
/// beyond the binomial noise of a common rate. Infinite, so the strata share the global
/// estimate, when fewer than two strata have targets, there are no decoys, or the excess is not
/// positive.
pub fn stratum_kappa(strata: &[(f64, f64)], k: f64) -> f64 {
    let live: Vec<&(f64, f64)> = strata.iter().filter(|(n, _)| *n > 0.0).collect();
    let s = live.len() as f64;
    let n_tot: f64 = live.iter().map(|(n, _)| n).sum();
    let x_tot: f64 = live.iter().map(|(_, x)| x).sum();
    if live.len() < 2 || x_tot <= 0.0 || k <= 0.0 {
        return f64::INFINITY;
    }
    let p = x_tot / n_tot;
    let v0 = p / k;
    let z: f64 = live
        .iter()
        .map(|(n, x)| n * (x / n - p).powi(2))
        .sum::<f64>()
        / v0;
    let sq: f64 = live.iter().map(|(n, _)| n * n).sum::<f64>() / n_tot;
    let denom = n_tot - sq - (s - 1.0);
    if denom <= 0.0 {
        return f64::INFINITY;
    }
    let rho = (z - (s - 1.0)) / denom;
    if rho <= 0.0 {
        f64::INFINITY
    } else {
        ((1.0 - rho) / rho).max(0.0)
    }
}

/// The score of the first step of `global` at q <= `level`, else of its last step; none when
/// it has no steps.
pub fn eb_cut(global: &Steps, level: f64) -> Option<f32> {
    global
        .at
        .iter()
        .zip(&global.q)
        .find(|(_, &q)| q <= level)
        .or_else(|| global.at.iter().zip(&global.q).next_back())
        .map(|(a, _)| *a)
}

/// The k-decoy walk of one stratum shrunk toward the fold's global steps:
/// `((d + 1) / k + d_counted + kappa q_global) / (t + kappa)`, made monotone.
pub struct StratumWalk<'g, const F: usize> {
    roles: [Role; F],
    k: f64,
    t: usize,
    d: usize,
    d_id: usize,
    global: &'g Steps,
    kappa: f64,
    running: f64,
    steps: Steps,
}

impl<'g, const F: usize> StratumWalk<'g, F> {
    /// A walk over a stratum with `local[f]` rows of family `f`, the families' `roles`, the
    /// fold's decoy ratio `k`, its global steps and the shrinkage `kappa`.
    pub fn new(
        k: f64,
        roles: [Role; F],
        local: [usize; F],
        global: &'g Steps,
        kappa: f64,
    ) -> Self {
        Self {
            roles,
            k,
            t: by_role(&roles, &local, Role::Target),
            d: by_role(&roles, &local, Role::Scaled),
            d_id: by_role(&roles, &local, Role::Counted),
            global,
            kappa,
            running: 1.0,
            steps: Steps::default(),
        }
    }

    /// Visits score `c` with `at[f]` rows of family `f` at it.
    pub fn visit(&mut self, c: f32, at: [usize; F]) {
        if at.iter().all(|&n| n == 0) {
            return;
        }
        let kappa = self.kappa;
        let global = self.global.at_or_below(c);
        let local = if kappa.is_finite() {
            ((self.d + 1) as f64 / self.k + self.d_id as f64 + kappa * global)
                / (self.t as f64 + kappa).max(1.0)
        } else {
            global
        };
        let v = local.min(1.0);
        if v < self.running || self.steps.at.is_empty() {
            self.running = self.running.min(v);
            self.steps.at.push(c);
            self.steps.q.push(self.running);
        }
        self.t -= by_role(&self.roles, &at, Role::Target);
        self.d -= by_role(&self.roles, &at, Role::Scaled);
        self.d_id -= by_role(&self.roles, &at, Role::Counted);
    }

    /// The steps, none when the walk visited no rows.
    pub fn finish(self) -> Option<Steps> {
        (!self.steps.at.is_empty()).then_some(self.steps)
    }
}
