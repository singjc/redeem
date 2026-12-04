//! Explicit-objective RT harmonization solver (`joint_pseudo_huber_fixed_scale_lm_v1`).
//!
//! # Objective
//!
//! For fitted TRAIN sources `s`, latent peptidoforms `p` observed in at least two fitted sources,
//! and source-native RT `y_sp` (within-source median over TRAIN records), the solver minimizes
//!
//! ```text
//! F(a, b, z) = sum_s sum_{p in P_s} rho((y_sp - a_s z_p - b_s) / sigma_s),   a_s > 0
//! rho(u)     = delta^2 (sqrt(1 + (u / delta)^2) - 1)        (pseudo-Huber, delta = huber_delta)
//! ```
//!
//! `rho` is the pseudo-Huber loss (Charbonnier, Blanc-Feraud, Aubert & Barlaud 1997; Hartley &
//! Zisserman 2003, appendix A6.8): quadratic near zero, linear tails with the same bounded
//! influence `|psi| < delta` as Huber's loss (Huber 1964), but twice continuously differentiable
//! with `rho'' > 0`, so Newton-type steps have no flat or kinked directions. `sigma_s` is a fixed,
//! TRAIN-only preliminary residual scale per source (1.4826 * MAD of leave-one-source-out
//! residuals of the deterministic initial fit, see `preliminary_scales`), following the
//! "M-estimator with a previously computed scale" construction (Maronna, Martin & Yohai 2006, sec. 2.7 and 4.4.2). With the scale fixed, `F` is a
//! single well-defined function, convex in every per-source `(a_s, b_s)` block and every `z_p`,
//! and invariant under the latent gauge `z -> alpha z + beta`, `a -> a / alpha`,
//! `b -> b - a beta / alpha` because residuals are measured in source-native units. Per-source
//! scales are deliberately not re-estimated jointly: concomitant per-source scales in a latent
//! factor model admit degenerate (Heywood-type) solutions where one source absorbs zero residual.
//!
//! # Algorithm
//!
//! Levenberg-Marquardt (Levenberg 1944; Marquardt 1963) with Nielsen's damping update
//! (Madsen, Nielsen & Tingleff 2004, sec. 3.2) on the Gauss-Newton model with the exact loss
//! curvature `rho''`. Marquardt scaling uses the IRLS curvature `psi(u)/u` (Holland & Welsch
//! 1977). The `z` block of the normal equations is diagonal and is eliminated with the Schur
//! complement as in sparse bundle adjustment (Triggs, McLauchlan, Hartley & Fitzgibbon 2000,
//! sec. 6.1); the reduced `2S x 2S` source system is solved by dense Cholesky. A step is accepted
//! only if it strictly decreases `F`, so the objective trajectory is monotone. Joint second-order
//! steps replace alternation because alternating minimization on missing-data bilinear models
//! converges slowly along weakly coupled directions (Buchanan & Fitzgibbon 2005). The median/MAD
//! latent gauge is re-fixed after every accepted step; this leaves `F` unchanged.
//!
//! Opt-in `model_curvature = irls_gauss_newton` replaces the step-generating model Hessian by the
//! Gauss-Newton matrix `J^T W J` with IRLS weights `W = psi(u) / (u sigma^2)` (positive
//! semidefinite; the bilinear `-psi/sigma` term is omitted). The objective, gradient, scales,
//! initial point, acceptance on measured decrease and stopping rule are unchanged. In residual
//! space the IRLS quadratic majorizes the pseudo-Huber loss (Huber 1981, sec. 7.8); it is not a
//! majorizer of `F` in the parameters because residuals are bilinear, so steps are still accepted
//! only on actual decrease. Expected trade-off: a linear (not quadratic) local rate.
//!
//! # Convergence criterion
//!
//! With the unchanged `convergence_tolerance` `tol`, the fit is reported converged only when, at
//! an accepted step, all three hold:
//! 1. relative objective decrease `(F_prev - F) / F <= tol`;
//! 2. the legacy RMS relative latent change `<= tol`;
//! 3. the RMS IRLS-scaled gradient (block Newton step in latent/relative units) `<= tol`;
//!
//! or, equivalently at the current iterate, when (3) holds and the next nearly undamped
//! (`lambda <= NEWTON_CHECK_MAX_DAMPING = 1e-2`) Newton correction would change the latent coordinate and the objective by at
//! most `tol` each (Newton-decrement test). The second form is needed because at the optimum the
//! achievable objective decrease is below the floating-point resolution of `F`, so a step cannot
//! be accepted by measured decrease. Exhausting `max_iterations` or failing to find a decreasing
//! step is reported as not converged.
//!
//! Every reduction is computed in a fixed order so results are bitwise deterministic for any
//! rayon thread count.

use super::{median, robust_scale, AffineRawFromLatent, AggregatedRt};
use anyhow::{anyhow, Result};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Maximum consecutive LM step rejections within one iteration before reporting a stall.
const MAX_REJECTIONS_PER_ITERATION: usize = 60;
/// Initial Marquardt damping relative to the Gauss-Newton diagonal.
const INITIAL_DAMPING: f64 = 1.0e-3;
/// Lower bound on the damping parameter (keeps the gauge-singular system positive definite).
const MIN_DAMPING: f64 = 1.0e-12;
/// Upper bound on the damping parameter; beyond it the step is numerically zero.
const MAX_DAMPING: f64 = 1.0e16;
/// Max Marquardt damping at which a declined Newton correction may certify convergence
/// (with Marquardt scaling the correction is then within ~1% of the undamped Newton step).
const NEWTON_CHECK_MAX_DAMPING: f64 = 1.0e-2;
/// Relative floor of the preliminary per-source residual scale.
const SCALE_FLOOR_RELATIVE: f64 = 1.0e-6;
/// Column block size of the dense Cholesky factorization.
const CHOLESKY_BLOCK: usize = 64;
/// Relative true-residual tolerance of the matrix-free reduced solve (an inexact-Newton forcing
/// term far below the outer tolerance; tighter values hit the kappa * eps accuracy floor).
const PCG_RELATIVE_TOLERANCE: f64 = 1.0e-8;
/// Hard cap on conjugate-gradient iterations per trial step.
const PCG_MAX_ITERATIONS: usize = 5000;
/// `Auto` uses the dense exact reduced solve up to this many sources (2S x 2S = 4096^2 doubles).
pub(super) const AUTO_DENSE_MAX_SOURCES: usize = 2048;

/// Reduced (Schur) system solver actually used.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum SchurSolve {
    DenseCholesky,
    ConjugateGradient,
}

/// Model Hessian used to generate LM steps (the objective and gradient are identical).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ModelCurvature {
    /// `rho''` curvature plus the bilinear `-psi/sigma` cross term (full Newton, may be indefinite).
    ExactNewton,
    /// `J^T W J` with `W = psi(u) / (u sigma^2)`: positive semidefinite Gauss-Newton/IRLS model.
    IrlsGaussNewton,
}

/// Why a versioned solver stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FoundationRtHarmonizationStopReason {
    /// The algorithm-specific convergence criterion was met.
    Converged,
    /// `max_iterations` was exhausted before the criterion was met.
    MaxIterations,
    /// No objective-decreasing LM step was found (damping exhausted).
    Stalled,
}

/// One accepted iteration of an RT harmonization fit.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FoundationRtHarmonizationIterationTrace {
    /// One-based iteration number.
    pub iteration: usize,
    /// RMS latent change divided by max(1, RMS previous latent), in the gauge-fixed coordinate.
    pub relative_latent_change: f64,
    /// Explicit objective after the iteration (`None` for the legacy heuristic).
    #[serde(default)]
    pub objective: Option<f64>,
    /// `(F_prev - F) / F` (`None` for the legacy heuristic).
    #[serde(default)]
    pub relative_objective_decrease: Option<f64>,
    /// RMS IRLS-scaled gradient measured before this iteration's step.
    #[serde(default)]
    pub scaled_gradient_rms: Option<f64>,
    /// Max-norm of the IRLS-scaled gradient measured before this iteration's step.
    #[serde(default)]
    pub scaled_gradient_max: Option<f64>,
    /// Marquardt damping used by the accepted step.
    #[serde(default)]
    pub damping: Option<f64>,
    /// Rejected trial steps before acceptance.
    #[serde(default)]
    pub rejected_steps: usize,
    /// Reduced-system solver iterations summed over trial steps (1 per dense solve).
    #[serde(default)]
    pub linear_solver_iterations: Option<usize>,
    /// Wall-clock seconds since the solver started (informational, not fingerprinted).
    #[serde(default)]
    pub elapsed_seconds: Option<f64>,
}

pub(super) struct JointFitOutput {
    pub models: BTreeMap<String, AffineRawFromLatent>,
    pub iterations: usize,
    pub converged: bool,
    pub stop_reason: FoundationRtHarmonizationStopReason,
    pub trace: Vec<FoundationRtHarmonizationIterationTrace>,
    pub residual_scales: BTreeMap<String, f64>,
    pub final_objective: f64,
    pub final_scaled_gradient_rms: f64,
    pub final_scaled_gradient_max: f64,
    /// `(latent change, relative predicted decrease)` of the declined final Newton correction
    /// when convergence was established by the second-order stopping test.
    pub final_newton_check: Option<(f64, f64)>,
}

/// TRAIN observations restricted to fitted sources and peptidoforms shared by >= 2 of them.
pub(super) struct ObservationGraph {
    pub sources: Vec<String>,
    pub peptides: Vec<String>,
    /// Observation range of each source (observations are stored source-major).
    source_offsets: Vec<usize>,
    obs_source: Vec<usize>,
    obs_peptide: Vec<usize>,
    obs_value: Vec<f64>,
    /// Observation range of each peptide inside `peptide_obs`.
    peptide_offsets: Vec<usize>,
    peptide_obs: Vec<usize>,
}

impl ObservationGraph {
    pub fn build(train: &AggregatedRt, fitted_sources: &[String]) -> Result<Self> {
        let source_index: BTreeMap<&str, usize> = fitted_sources
            .iter()
            .enumerate()
            .map(|(index, source)| (source.as_str(), index))
            .collect();
        let mut peptide_counts = BTreeMap::<&str, usize>::new();
        for source in fitted_sources {
            let peptides = train
                .get(source)
                .ok_or_else(|| anyhow!("missing RT source {source}"))?;
            for peptide in peptides.keys() {
                *peptide_counts.entry(peptide.as_str()).or_insert(0) += 1;
            }
        }
        let peptides: Vec<String> = peptide_counts
            .iter()
            .filter(|(_, &count)| count >= 2)
            .map(|(peptide, _)| (*peptide).to_string())
            .collect();
        let peptide_index: BTreeMap<&str, usize> = peptides
            .iter()
            .enumerate()
            .map(|(index, peptide)| (peptide.as_str(), index))
            .collect();

        let mut source_offsets = Vec::with_capacity(fitted_sources.len() + 1);
        let mut obs_source = Vec::new();
        let mut obs_peptide = Vec::new();
        let mut obs_value = Vec::new();
        source_offsets.push(0);
        for source in fitted_sources {
            let s = source_index[source.as_str()];
            for (peptide, &raw) in &train[source] {
                if let Some(&p) = peptide_index.get(peptide.as_str()) {
                    obs_source.push(s);
                    obs_peptide.push(p);
                    obs_value.push(raw);
                }
            }
            source_offsets.push(obs_source.len());
        }
        let mut peptide_offsets = vec![0usize; peptides.len() + 1];
        for &p in &obs_peptide {
            peptide_offsets[p + 1] += 1;
        }
        for p in 0..peptides.len() {
            peptide_offsets[p + 1] += peptide_offsets[p];
        }
        let mut cursor = peptide_offsets.clone();
        let mut peptide_obs = vec![0usize; obs_peptide.len()];
        // Source-major insertion keeps each peptide's observations in source order.
        for (obs, &p) in obs_peptide.iter().enumerate() {
            peptide_obs[cursor[p]] = obs;
            cursor[p] += 1;
        }
        Ok(Self {
            sources: fitted_sources.to_vec(),
            peptides,
            source_offsets,
            obs_source,
            obs_peptide,
            obs_value,
            peptide_offsets,
            peptide_obs,
        })
    }

    pub fn observations(&self) -> usize {
        self.obs_value.len()
    }

    fn source_range(&self, s: usize) -> std::ops::Range<usize> {
        self.source_offsets[s]..self.source_offsets[s + 1]
    }

    fn peptide_observations(&self, p: usize) -> &[usize] {
        &self.peptide_obs[self.peptide_offsets[p]..self.peptide_offsets[p + 1]]
    }
}

#[derive(Clone)]
struct Params {
    a: Vec<f64>,
    b: Vec<f64>,
    z: Vec<f64>,
}

/// Pseudo-Huber loss terms `(rho, rho'', psi(u)/u)` for `rho(u) = delta^2 (sqrt(1 + (u/delta)^2) - 1)`.
///
/// `rho` is evaluated as `u^2 / (t + 1)` with `t = sqrt(1 + (u/delta)^2)`, algebraically equal
/// but free of the cancellation in `delta^2 (t - 1)` for large `delta`.
#[inline]
fn pseudo_huber(u: f64, delta: f64) -> (f64, f64, f64) {
    let t = (1.0 + (u / delta).powi(2)).sqrt();
    (u * u / (t + 1.0), 1.0 / (t * t * t), 1.0 / t)
}

struct Problem<'a> {
    graph: &'a ObservationGraph,
    sigma: Vec<f64>,
    delta: f64,
    schur: SchurSolve,
    curvature: ModelCurvature,
}

/// Gauss-Newton model of `F` at the current point.
///
/// The model Hessian uses the exact loss curvature `rho''`; IRLS weights `psi(u)/u` are used for
/// Marquardt damping scales, for a positive-definite block modification if a block's exact
/// curvature is numerically singular (adds a PSD term), and for stationarity units.
struct NormalEquations {
    /// Per source model Hessian block: [uaa, uab, ubb].
    source_hessian: Vec<[f64; 3]>,
    /// Per source gradient: [g_a, g_b].
    source_gradient: Vec<[f64; 2]>,
    peptide_hessian: Vec<f64>,
    peptide_gradient: Vec<f64>,
    /// Per source IRLS block: [uaa, uab, ubb].
    source_irls: Vec<[f64; 3]>,
    peptide_irls: Vec<f64>,
    /// Per observation Hessian cross terms `[d2F/da_s dz_p, d2F/db_s dz_p]`
    /// `= [rho'' a_s z_p / sigma^2 - psi(u) / sigma, rho'' a_s / sigma^2]`. The `-psi/sigma` term
    /// is the second-order bilinear coupling that Gauss-Newton drops; keeping it gives the full
    /// Newton Hessian (damped Newton, Buchanan & Fitzgibbon 2005), which is what restores fast
    /// local convergence when residuals are large (heavy-tailed RT disagreements).
    obs_cross: Vec<[f64; 2]>,
}

impl<'a> Problem<'a> {
    fn objective(&self, params: &Params) -> f64 {
        let graph = self.graph;
        let per_source: Vec<f64> = (0..graph.sources.len())
            .into_par_iter()
            .map(|s| {
                let mut total = 0.0f64;
                for obs in graph.source_range(s) {
                    let p = graph.obs_peptide[obs];
                    let r = graph.obs_value[obs] - params.a[s] * params.z[p] - params.b[s];
                    total += pseudo_huber(r / self.sigma[s], self.delta).0;
                }
                total
            })
            .collect();
        per_source.iter().sum()
    }

    fn normal_equations(&self, params: &Params) -> NormalEquations {
        let graph = self.graph;
        let n_obs = graph.observations();
        // Per observation: exact curvature, IRLS curvature, and psi(u)/sigma (gradient weight).
        let irls_model = self.curvature == ModelCurvature::IrlsGaussNewton;
        let per_obs: Vec<(f64, f64, f64)> = (0..n_obs)
            .into_par_iter()
            .map(|obs| {
                let s = graph.obs_source[obs];
                let p = graph.obs_peptide[obs];
                let r = graph.obs_value[obs] - params.a[s] * params.z[p] - params.b[s];
                let sigma = self.sigma[s];
                let u = r / sigma;
                let (_, curvature, weight) = pseudo_huber(u, self.delta);
                let irls = weight / (sigma * sigma);
                // Model curvature c: exact rho''/sigma^2, or the IRLS weight (J^T W J model).
                let exact = if irls_model {
                    irls
                } else {
                    curvature / (sigma * sigma)
                };
                (exact, irls, irls * r)
            })
            .collect();
        let source_blocks: Vec<([f64; 3], [f64; 3], [f64; 2])> = (0..graph.sources.len())
            .into_par_iter()
            .map(|s| {
                let mut exact = [0.0f64; 3];
                let mut irls = [0.0f64; 3];
                let mut gradient = [0.0f64; 2];
                let mut inside = 0usize;
                for obs in graph.source_range(s) {
                    let z = params.z[graph.obs_peptide[obs]];
                    let (c, w, psi) = per_obs[obs];
                    if c > 0.0 {
                        inside += 1;
                    }
                    exact[0] += c * z * z;
                    exact[1] += c * z;
                    exact[2] += c;
                    irls[0] += w * z * z;
                    irls[1] += w * z;
                    irls[2] += w;
                    gradient[0] -= psi * z;
                    gradient[1] -= psi;
                }
                let det = exact[0] * exact[2] - exact[1] * exact[1];
                if inside < 2 || !(det > 1.0e-12 * exact[0] * exact[2]) {
                    exact = irls;
                }
                (exact, irls, gradient)
            })
            .collect();
        let peptide_blocks: Vec<(f64, f64, f64)> = (0..graph.peptides.len())
            .into_par_iter()
            .map(|p| {
                let (mut v, mut v_irls, mut g) = (0.0f64, 0.0f64, 0.0f64);
                for &obs in graph.peptide_observations(p) {
                    let a = params.a[graph.obs_source[obs]];
                    let (c, w, psi) = per_obs[obs];
                    v += c * a * a;
                    v_irls += w * a * a;
                    g -= psi * a;
                }
                if !(v > 0.0) {
                    v = v_irls;
                }
                (v, v_irls, g)
            })
            .collect();
        NormalEquations {
            source_hessian: source_blocks.iter().map(|b| b.0).collect(),
            source_irls: source_blocks.iter().map(|b| b.1).collect(),
            source_gradient: source_blocks.iter().map(|b| b.2).collect(),
            peptide_hessian: peptide_blocks.iter().map(|b| b.0).collect(),
            peptide_irls: peptide_blocks.iter().map(|b| b.1).collect(),
            peptide_gradient: peptide_blocks.iter().map(|b| b.2).collect(),
            obs_cross: (0..n_obs)
                .into_par_iter()
                .map(|obs| {
                    let (c, _, psi) = per_obs[obs];
                    let a = params.a[graph.obs_source[obs]];
                    let z = params.z[graph.obs_peptide[obs]];
                    // The bilinear -psi/sigma term belongs to the exact Hessian only; J^T W J
                    // omits it, which keeps the IRLS model positive semidefinite.
                    let bilinear = if irls_model { 0.0 } else { psi };
                    [c * a * z - bilinear, c * a]
                })
                .collect(),
        }
    }

    /// Block-Newton (IRLS curvature) step lengths in latent / relative-slope units.
    fn scaled_gradient(&self, params: &Params, normal: &NormalEquations) -> (f64, f64) {
        let mut sum_sq = 0.0f64;
        let mut max_abs = 0.0f64;
        let mut count = 0usize;
        for (&v, &g) in normal.peptide_irls.iter().zip(&normal.peptide_gradient) {
            let step = if v > 0.0 { g / v } else { 0.0 };
            sum_sq += step * step;
            max_abs = max_abs.max(step.abs());
            count += 1;
        }
        for (s, (h, g)) in normal
            .source_irls
            .iter()
            .zip(&normal.source_gradient)
            .enumerate()
        {
            let det = h[0] * h[2] - h[1] * h[1];
            let (da, db) = if det > 0.0 {
                (
                    (h[2] * g[0] - h[1] * g[1]) / det,
                    (h[0] * g[1] - h[1] * g[0]) / det,
                )
            } else {
                (0.0, 0.0)
            };
            for value in [da / params.a[s], db / params.a[s]] {
                sum_sq += value * value;
                max_abs = max_abs.max(value.abs());
                count += 1;
            }
        }
        ((sum_sq / count.max(1) as f64).sqrt(), max_abs)
    }

    /// Solve the Marquardt-damped Gauss-Newton system by Schur complement.
    /// Returns the step and the predicted model decrease, or `None` if not positive definite.
    fn damped_step(
        &self,
        params: &Params,
        normal: &NormalEquations,
        damping: f64,
    ) -> Option<(Params, f64, usize)> {
        let graph = self.graph;
        let n_sources = graph.sources.len();
        let n = 2 * n_sources;
        // Marquardt scaling by the IRLS diagonal (strictly positive, unlike the exact curvature).
        let source_diag: Vec<[f64; 2]> = normal
            .source_irls
            .iter()
            .map(|h| [h[0].max(f64::MIN_POSITIVE), h[2].max(f64::MIN_POSITIVE)])
            .collect();
        let peptide_diag: Vec<f64> = normal
            .peptide_irls
            .iter()
            .map(|&v| v.max(f64::MIN_POSITIVE))
            .collect();
        let peptide_damped: Vec<f64> = normal
            .peptide_hessian
            .iter()
            .zip(&peptide_diag)
            .map(|(&v, &d)| v + damping * d)
            .collect();

        // Reduced system S = Ud - W Vd^-1 W^T, rhs = -g_s + W Vd^-1 g_z, with
        // W_(s,p) = c_sp a_s (z_p, 1)^T the source/peptide cross curvature.
        let source_damped: Vec<[f64; 3]> = normal
            .source_hessian
            .iter()
            .zip(&source_diag)
            .map(|(h, d)| [h[0] + damping * d[0], h[1], h[2] + damping * d[1]])
            .collect();
        let rhs: Vec<f64> = (0..n_sources)
            .into_par_iter()
            .flat_map_iter(|s| {
                let mut block = [-normal.source_gradient[s][0], -normal.source_gradient[s][1]];
                let a_s = params.a[s];
                for obs in graph.source_range(s) {
                    let p = graph.obs_peptide[obs];
                    let w = normal.obs_cross[obs];
                    let scale = normal.peptide_gradient[p] / peptide_damped[p];
                    block[0] += w[0] * scale;
                    block[1] += w[1] * scale;
                }
                block
            })
            .collect();
        let (source_step, linear_iterations) = match self.schur {
            SchurSolve::DenseCholesky => (
                self.dense_schur_solve(params, normal, &source_damped, &peptide_damped, &rhs)?,
                1,
            ),
            SchurSolve::ConjugateGradient => {
                self.pcg_schur_solve(params, normal, &source_damped, &peptide_damped, &rhs)?
            }
        };
        let peptide_step: Vec<f64> = (0..graph.peptides.len())
            .into_par_iter()
            .map(|p| {
                let mut value = -normal.peptide_gradient[p];
                for &obs in graph.peptide_observations(p) {
                    let t = graph.obs_source[obs];
                    let w = normal.obs_cross[obs];
                    value -= w[0] * source_step[2 * t] + w[1] * source_step[2 * t + 1];
                }
                value / peptide_damped[p]
            })
            .collect();

        // Predicted decrease of the undamped Gauss-Newton model for this (possibly inexact)
        // step h = (ds, dz(ds)): pred = -M(h) + lambda/2 h^T D h with the damped model value
        // M(h) = g_s.ds + ds^T Ud ds / 2 - sum_p Vd_p dz_p^2 / 2 (z eliminated exactly).
        // For the exact solve this equals 0.5 h^T (lambda D h - g) (Madsen, Nielsen & Tingleff
        // 2004, eq. 3.9); CG iterates from zero decrease the reduced quadratic monotonically, so
        // it is positive whenever the gradient is nonzero.
        let mut damped_model = 0.0f64;
        let mut damping_energy = 0.0f64;
        for s in 0..n_sources {
            let (da, db) = (source_step[2 * s], source_step[2 * s + 1]);
            let u = source_damped[s];
            damped_model += normal.source_gradient[s][0] * da + normal.source_gradient[s][1] * db;
            damped_model += 0.5 * (u[0] * da * da + 2.0 * u[1] * da * db + u[2] * db * db);
            damping_energy += source_diag[s][0] * da * da + source_diag[s][1] * db * db;
        }
        for p in 0..graph.peptides.len() {
            let dz = peptide_step[p];
            damped_model -= 0.5 * peptide_damped[p] * dz * dz;
            damping_energy += peptide_diag[p] * dz * dz;
        }
        let predicted = -damped_model + 0.5 * damping * damping_energy;

        let mut candidate = params.clone();
        for s in 0..n_sources {
            candidate.a[s] += source_step[2 * s];
            candidate.b[s] += source_step[2 * s + 1];
        }
        for (z, dz) in candidate.z.iter_mut().zip(&peptide_step) {
            *z += dz;
        }
        let finite = candidate.a.iter().all(|v| v.is_finite() && *v > 0.0)
            && candidate.b.iter().all(|v| v.is_finite())
            && candidate.z.iter().all(|v| v.is_finite());
        if !finite || !(predicted.is_finite()) {
            return None;
        }
        Some((candidate, predicted, linear_iterations))
    }

    /// Exact reduced solve: dense assembly (cost sum_p k_p^2) and blocked Cholesky (O(S^3)).
    fn dense_schur_solve(
        &self,
        params: &Params,
        normal: &NormalEquations,
        source_damped: &[[f64; 3]],
        peptide_damped: &[f64],
        rhs: &[f64],
    ) -> Option<Vec<f64>> {
        let graph = self.graph;
        let n = 2 * graph.sources.len();
        let mut matrix = vec![0.0f64; n * n];
        matrix
            .par_chunks_mut(2 * n)
            .enumerate()
            .for_each(|(s, rows)| {
                let u = source_damped[s];
                rows[2 * s] += u[0];
                rows[2 * s + 1] += u[1];
                rows[n + 2 * s] += u[1];
                rows[n + 2 * s + 1] += u[2];
                let a_s = params.a[s];
                for obs in graph.source_range(s) {
                    let p = graph.obs_peptide[obs];
                    let wi = normal.obs_cross[obs];
                    let inv_v = 1.0 / peptide_damped[p];
                    for &other in graph.peptide_observations(p) {
                        let t = graph.obs_source[other];
                        let wj = normal.obs_cross[other];
                        rows[2 * t] -= wi[0] * wj[0] * inv_v;
                        rows[2 * t + 1] -= wi[0] * wj[1] * inv_v;
                        rows[n + 2 * t] -= wi[1] * wj[0] * inv_v;
                        rows[n + 2 * t + 1] -= wi[1] * wj[1] * inv_v;
                    }
                }
            });
        if !cholesky_in_place(&mut matrix, n) {
            return None;
        }
        Some(cholesky_solve(&matrix, n, rhs))
    }

    /// Matrix-free reduced solve: block-Jacobi preconditioned conjugate gradients (Hestenes &
    /// Stiefel 1952) on S = Ud - W Vd^-1 W^T, applied in O(observations) per iteration without
    /// forming S ("iterative Schur", Agarwal, Snavely, Seitz & Szeliski 2010). The
    /// preconditioner is the exact 2x2 per-source diagonal block of S.
    fn pcg_schur_solve(
        &self,
        params: &Params,
        normal: &NormalEquations,
        source_damped: &[[f64; 3]],
        peptide_damped: &[f64],
        rhs: &[f64],
    ) -> Option<(Vec<f64>, usize)> {
        let graph = self.graph;
        let n_sources = graph.sources.len();
        let n = 2 * n_sources;
        // Per-source diagonal block of S, inverted.
        let preconditioner: Vec<[f64; 3]> = (0..n_sources)
            .into_par_iter()
            .map(|s| {
                let mut block = source_damped[s];
                let a_s = params.a[s];
                for obs in graph.source_range(s) {
                    let p = graph.obs_peptide[obs];
                    let w = normal.obs_cross[obs];
                    let inv_v = 1.0 / peptide_damped[p];
                    block[0] -= w[0] * w[0] * inv_v;
                    block[1] -= w[0] * w[1] * inv_v;
                    block[2] -= w[1] * w[1] * inv_v;
                }
                let det = block[0] * block[2] - block[1] * block[1];
                if det > 0.0 && block[0] > 0.0 {
                    [block[2] / det, -block[1] / det, block[0] / det]
                } else {
                    [f64::NAN; 3]
                }
            })
            .collect();
        if preconditioner.iter().any(|b| !b[0].is_finite()) {
            return None;
        }
        let apply = |x: &[f64]| -> Vec<f64> {
            let peptide_t: Vec<f64> = (0..graph.peptides.len())
                .into_par_iter()
                .map(|p| {
                    let mut t = 0.0f64;
                    for &obs in graph.peptide_observations(p) {
                        let s = graph.obs_source[obs];
                        let w = normal.obs_cross[obs];
                        t += w[0] * x[2 * s] + w[1] * x[2 * s + 1];
                    }
                    t / peptide_damped[p]
                })
                .collect();
            (0..n_sources)
                .into_par_iter()
                .flat_map_iter(|s| {
                    let u = source_damped[s];
                    let mut y = [
                        u[0] * x[2 * s] + u[1] * x[2 * s + 1],
                        u[1] * x[2 * s] + u[2] * x[2 * s + 1],
                    ];
                    let a_s = params.a[s];
                    for obs in graph.source_range(s) {
                        let p = graph.obs_peptide[obs];
                        let w = normal.obs_cross[obs];
                        y[0] -= w[0] * peptide_t[p];
                        y[1] -= w[1] * peptide_t[p];
                    }
                    y
                })
                .collect()
        };
        let precondition = |r: &[f64]| -> Vec<f64> {
            (0..n_sources)
                .flat_map(|s| {
                    let m = preconditioner[s];
                    [
                        m[0] * r[2 * s] + m[1] * r[2 * s + 1],
                        m[1] * r[2 * s] + m[2] * r[2 * s + 1],
                    ]
                })
                .collect()
        };
        let max_iterations = PCG_MAX_ITERATIONS.min(10 * n).max(50);
        preconditioned_conjugate_gradient(
            &apply,
            &precondition,
            rhs,
            max_iterations,
            PCG_RELATIVE_TOLERANCE,
        )
    }
}

/// Second-order stopping predicate: the declined correction must be a genuine descent step
/// (finite, non-negative predicted decrease; a negative value means a non-descent model and can
/// never certify convergence) whose latent change and relative predicted decrease are <= `tol`.
fn newton_check_passes(step_change: f64, relative_predicted: f64, tolerance: f64) -> bool {
    step_change.is_finite()
        && relative_predicted.is_finite()
        && (0.0..=tolerance).contains(&step_change)
        && (0.0..=tolerance).contains(&relative_predicted)
}

fn dot(left: &[f64], right: &[f64]) -> f64 {
    left.iter().zip(right).map(|(x, y)| x * y).sum()
}

/// Preconditioned conjugate gradients (Hestenes & Stiefel 1952) for an SPD operator.
///
/// Returns `Some((x, iterations))` only if the TRUE residual `||rhs - A x||` (recomputed, not the
/// recursively updated one) is at most `tolerance * ||rhs||` and everything is finite. Returns
/// `None` when the iteration cap is exhausted, a non-positive or non-finite curvature `p^T A p`
/// shows the operator is not SPD, or the preconditioner is not SPD on the residual. When the
/// recursive residual meets the tolerance but the true one does not, the residual is replaced by
/// the true residual and the iteration restarts (residual replacement, van der Vorst & Ye 2000).
pub(super) fn preconditioned_conjugate_gradient(
    apply: &dyn Fn(&[f64]) -> Vec<f64>,
    precondition: &dyn Fn(&[f64]) -> Vec<f64>,
    rhs: &[f64],
    max_iterations: usize,
    tolerance: f64,
) -> Option<(Vec<f64>, usize)> {
    let n = rhs.len();
    if rhs.iter().any(|v| !v.is_finite()) {
        return None;
    }
    let rhs_norm = dot(rhs, rhs).sqrt();
    let mut x = vec![0.0f64; n];
    if rhs_norm == 0.0 {
        return Some((x, 0));
    }
    let threshold = tolerance * rhs_norm;
    let mut r = rhs.to_vec();
    let mut z = precondition(&r);
    let mut rz = dot(&r, &z);
    if !(rz > 0.0 && rz.is_finite()) {
        return None;
    }
    let mut direction = z.clone();
    for iteration in 1..=max_iterations {
        let q = apply(&direction);
        let curvature = dot(&direction, &q);
        if !(curvature > 0.0 && curvature.is_finite()) {
            return None;
        }
        let alpha = rz / curvature;
        if !alpha.is_finite() {
            return None;
        }
        for i in 0..n {
            x[i] += alpha * direction[i];
            r[i] -= alpha * q[i];
        }
        if dot(&r, &r).sqrt() <= threshold {
            let ax = apply(&x);
            let true_residual: Vec<f64> = rhs.iter().zip(&ax).map(|(b, v)| b - v).collect();
            let true_norm = dot(&true_residual, &true_residual).sqrt();
            if !true_norm.is_finite() || x.iter().any(|v| !v.is_finite()) {
                return None;
            }
            if true_norm <= threshold {
                return Some((x, iteration));
            }
            r = true_residual;
            z = precondition(&r);
            rz = dot(&r, &z);
            if !(rz > 0.0 && rz.is_finite()) {
                return None;
            }
            direction = z;
            continue;
        }
        z = precondition(&r);
        let rz_next = dot(&r, &z);
        if !(rz_next > 0.0 && rz_next.is_finite()) {
            return None;
        }
        let beta = rz_next / rz;
        rz = rz_next;
        for i in 0..n {
            direction[i] = z[i] + beta * direction[i];
        }
    }
    None
}

/// In-place lower Cholesky factorization of a dense symmetric row-major matrix.
///
/// Blocked right-looking variant; each entry is updated by a fixed operation sequence, so the
/// result is independent of the rayon thread count.
fn cholesky_in_place(matrix: &mut [f64], n: usize) -> bool {
    let mut block_start = 0usize;
    while block_start < n {
        let block_end = (block_start + CHOLESKY_BLOCK).min(n);
        for j in block_start..block_end {
            let row_j = &matrix[j * n + block_start..j * n + j];
            let pivot = matrix[j * n + j] - row_j.iter().map(|v| v * v).sum::<f64>();
            if !(pivot > 0.0 && pivot.is_finite()) {
                return false;
            }
            let l_jj = pivot.sqrt();
            matrix[j * n + j] = l_jj;
            let row_j: Vec<f64> = matrix[j * n + block_start..j * n + j].to_vec();
            matrix[(j + 1) * n..].par_chunks_mut(n).for_each(|row| {
                let dot: f64 = row[block_start..j]
                    .iter()
                    .zip(&row_j)
                    .map(|(x, y)| x * y)
                    .sum();
                row[j] = (row[j] - dot) / l_jj;
            });
        }
        if block_end < n {
            let width = block_end - block_start;
            let panel: Vec<f64> = (block_end..n)
                .flat_map(|i| {
                    matrix[i * n + block_start..i * n + block_end]
                        .iter()
                        .copied()
                })
                .collect();
            matrix[block_end * n..]
                .par_chunks_mut(n)
                .enumerate()
                .for_each(|(offset, row)| {
                    let i = block_end + offset;
                    let panel_i = &panel[offset * width..(offset + 1) * width];
                    for j in block_end..=i {
                        let panel_j = &panel[(j - block_end) * width..(j - block_end + 1) * width];
                        let dot: f64 = panel_i.iter().zip(panel_j).map(|(x, y)| x * y).sum();
                        row[j] -= dot;
                    }
                });
        }
        block_start = block_end;
    }
    true
}

fn cholesky_solve(factor: &[f64], n: usize, rhs: &[f64]) -> Vec<f64> {
    let mut y = rhs.to_vec();
    for i in 0..n {
        let dot: f64 = (0..i).map(|k| factor[i * n + k] * y[k]).sum();
        y[i] = (y[i] - dot) / factor[i * n + i];
    }
    for i in (0..n).rev() {
        let dot: f64 = ((i + 1)..n).map(|k| factor[k * n + i] * y[k]).sum();
        y[i] = (y[i] - dot) / factor[i * n + i];
    }
    y
}

fn gauge_fix(params: &mut Params) -> Result<()> {
    let mut values = params.z.clone();
    let med = median(&mut values)?;
    let scale = robust_scale(&params.z, med)?;
    for z in &mut params.z {
        *z = (*z - med) / scale;
    }
    for (a, b) in params.a.iter_mut().zip(params.b.iter_mut()) {
        *b += *a * med;
        *a *= scale;
    }
    Ok(())
}

fn relative_change(old: &[f64], new: &[f64]) -> f64 {
    let mut numerator = 0.0f64;
    let mut denominator = 0.0f64;
    for (&previous, &value) in old.iter().zip(new) {
        numerator += (value - previous).powi(2);
        denominator += previous.powi(2);
    }
    let count = old.len().max(1) as f64;
    (numerator / count).sqrt() / (denominator / count).sqrt().max(1.0)
}

/// Fixed preliminary scale: 1.4826 * MAD of leave-one-source-out residuals of the initial
/// per-source robust fit, floored at `SCALE_FLOOR_RELATIVE` times the source-native spread.
///
/// For observation `(s, p)` the reference latent value is the median of the inverse initial-fit
/// estimates `(y_tp - b_t) / a_t` over the OTHER sources `t != s` of peptide `p`. Using the
/// pooled consensus instead would bias the scale of a source toward zero whenever it supplies the
/// median itself (e.g. two- or three-source peptides), giving it an arbitrarily large weight
/// (self-influence; cf. deleted/jackknife residuals, Cook & Weisberg 1982, ch. 2).
pub(super) fn preliminary_scales(
    graph: &ObservationGraph,
    models: &[AffineRawFromLatent],
) -> Result<(Vec<f64>, Vec<PreliminaryScaleSupport>)> {
    let estimate: Vec<f64> = (0..graph.observations())
        .map(|obs| {
            let model = models[graph.obs_source[obs]];
            (graph.obs_value[obs] - model.intercept) / model.slope
        })
        .collect();
    let mut leave_out = vec![f64::NAN; graph.observations()];
    let per_peptide: Vec<Vec<(usize, f64)>> = (0..graph.peptides.len())
        .into_par_iter()
        .map(|p| {
            let observations = graph.peptide_observations(p);
            let mut sorted: Vec<(f64, usize)> = observations
                .iter()
                .map(|&obs| (estimate[obs], obs))
                .collect();
            sorted.sort_by(|left, right| left.0.total_cmp(&right.0).then(left.1.cmp(&right.1)));
            let k = sorted.len();
            let remaining = k - 1;
            (0..k)
                .map(|removed| {
                    // Value at index i of the sorted list with position `removed` deleted.
                    let at = |i: usize| sorted[if i < removed { i } else { i + 1 }].0;
                    let middle = remaining / 2;
                    let value = if remaining % 2 == 1 {
                        at(middle)
                    } else {
                        0.5 * (at(middle - 1) + at(middle))
                    };
                    (sorted[removed].1, value)
                })
                .collect()
        })
        .collect();
    for (obs, value) in per_peptide.into_iter().flatten() {
        leave_out[obs] = value;
    }
    (0..graph.sources.len())
        .map(|s| {
            let range = graph.source_range(s);
            let model = models[s];
            let mut residuals: Vec<f64> = range
                .clone()
                .map(|obs| {
                    (graph.obs_value[obs] - model.slope * leave_out[obs] - model.intercept).abs()
                })
                .collect();
            let mad = 1.4826 * median(&mut residuals)?;
            let mut values: Vec<f64> = range.map(|obs| graph.obs_value[obs]).collect();
            let center = median(&mut values)?;
            let spread = robust_scale(&values, center)?;
            let floor = SCALE_FLOOR_RELATIVE * spread;
            let sigma = mad.max(floor);
            if !(sigma > 0.0 && sigma.is_finite()) {
                anyhow::bail!(
                    "RT source '{}' has a degenerate preliminary residual scale",
                    graph.sources[s]
                );
            }
            let single_reference = graph
                .source_range(s)
                .filter(|&obs| graph.peptide_observations(graph.obs_peptide[obs]).len() == 2)
                .count();
            Ok((
                sigma,
                PreliminaryScaleSupport {
                    observations: graph.source_range(s).len(),
                    single_reference_observations: single_reference,
                    floored: mad < floor,
                },
            ))
        })
        .collect::<Result<Vec<_>>>()
        .map(|items| items.into_iter().unzip())
}

/// Identifier of the preliminary scale specification (hashed into v1 calibration ids).
pub(super) const PRELIMINARY_SCALE_METHOD: &str = "leave_one_source_out_mad";

/// Support of one source's deleted-residual scale estimate.
#[derive(Debug, Clone, Copy)]
pub(super) struct PreliminaryScaleSupport {
    /// Deleted residuals (shared TRAIN observations of the source).
    pub observations: usize,
    /// Deleted residuals whose reference is a single other source (two-source peptides).
    pub single_reference_observations: usize,
    /// Whether the MAD fell below the relative floor and the floor was used.
    pub floored: bool,
}

/// Evaluate the v1 objective at arbitrary models/latent (e.g. legacy output) for comparison.
pub(super) fn objective_at(
    graph: &ObservationGraph,
    sigma: &[f64],
    delta: f64,
    models: &[AffineRawFromLatent],
    latent: &[f64],
) -> f64 {
    let problem = Problem {
        graph,
        sigma: sigma.to_vec(),
        delta,
        schur: SchurSolve::DenseCholesky,
        curvature: ModelCurvature::ExactNewton,
    };
    problem.objective(&Params {
        a: models.iter().map(|m| m.slope).collect(),
        b: models.iter().map(|m| m.intercept).collect(),
        z: latent.to_vec(),
    })
}

pub(super) struct JointFitInput<'a> {
    pub graph: &'a ObservationGraph,
    pub initial_latent: Vec<f64>,
    pub initial_models: Vec<AffineRawFromLatent>,
    pub sigma: Vec<f64>,
    pub delta: f64,
    pub max_iterations: usize,
    pub tolerance: f64,
    pub schur: SchurSolve,
    pub curvature: ModelCurvature,
}

pub(super) fn fit_joint_pseudo_huber(input: JointFitInput<'_>) -> Result<JointFitOutput> {
    let graph = input.graph;
    let problem = Problem {
        graph,
        sigma: input.sigma.clone(),
        delta: input.delta,
        schur: input.schur,
        curvature: input.curvature,
    };
    let started = std::time::Instant::now();
    let mut params = Params {
        a: input.initial_models.iter().map(|m| m.slope).collect(),
        b: input.initial_models.iter().map(|m| m.intercept).collect(),
        z: input.initial_latent,
    };
    if params.a.iter().any(|a| !(*a > 0.0 && a.is_finite())) {
        anyhow::bail!("RT harmonization initial affine slopes must be positive and finite");
    }
    gauge_fix(&mut params)?;
    let mut objective = problem.objective(&params);
    let mut damping = INITIAL_DAMPING;
    let mut damping_growth = 2.0f64;
    let mut trace = Vec::new();
    let mut last_step_small = false;
    let mut stop_reason = FoundationRtHarmonizationStopReason::MaxIterations;
    let mut iterations = 0usize;
    let mut normal = problem.normal_equations(&params);
    let mut stationarity = problem.scaled_gradient(&params, &normal);
    let mut newton_check: Option<(f64, f64)> = None;

    for iteration in 1..=input.max_iterations {
        if last_step_small && stationarity.0 <= input.tolerance {
            stop_reason = FoundationRtHarmonizationStopReason::Converged;
            break;
        }
        let mut rejected = 0usize;
        let mut linear_iterations = 0usize;
        let accepted = loop {
            if rejected >= MAX_REJECTIONS_PER_ITERATION || damping > MAX_DAMPING {
                break None;
            }
            let trial = problem.damped_step(&params, &normal, damping);
            // Second-order stopping test at the current iterate (Newton-decrement style, Boyd &
            // Vandenberghe 2004, sec. 9.5.1): near the optimum the objective decrease of the
            // next step falls below the floating-point resolution of F, so acceptance by actual
            // decrease is uninformative. The iterate is declared converged if the gradient test
            // holds AND the proposed (nearly undamped) Newton correction would change the latent
            // coordinate and the objective by at most `tol`.
            if let Some((candidate, predicted, _)) = &trial {
                if stationarity.0 <= input.tolerance && damping <= NEWTON_CHECK_MAX_DAMPING {
                    let mut fixed = candidate.clone();
                    if gauge_fix(&mut fixed).is_ok() {
                        let step_change = relative_change(&params.z, &fixed.z);
                        let relative_predicted = predicted / objective.max(f64::MIN_POSITIVE);
                        if newton_check_passes(step_change, relative_predicted, input.tolerance) {
                            newton_check = Some((step_change, relative_predicted));
                            break None;
                        }
                    }
                }
            }
            let accepted = trial.and_then(|(mut candidate, predicted, linear)| {
                linear_iterations += linear;
                let candidate_objective = problem.objective(&candidate);
                let actual = objective - candidate_objective;
                if actual > 0.0 && predicted > 0.0 {
                    let gain = actual / predicted;
                    damping = (damping * (1.0f64 / 3.0).max(1.0 - (2.0 * gain - 1.0).powi(3)))
                        .max(MIN_DAMPING);
                    damping_growth = 2.0;
                    gauge_fix(&mut candidate).ok()?;
                    Some((candidate, candidate_objective))
                } else {
                    None
                }
            });
            match accepted {
                Some(value) => break Some(value),
                None => {
                    damping *= damping_growth;
                    damping_growth *= 2.0;
                    rejected += 1;
                }
            }
        };
        if newton_check.is_some() {
            stop_reason = FoundationRtHarmonizationStopReason::Converged;
            break;
        }
        iterations = iteration;
        let Some((candidate, candidate_objective)) = accepted else {
            stop_reason = FoundationRtHarmonizationStopReason::Stalled;
            break;
        };
        let latent_change = relative_change(&params.z, &candidate.z);
        let objective_decrease =
            (objective - candidate_objective) / candidate_objective.max(f64::MIN_POSITIVE);
        trace.push(FoundationRtHarmonizationIterationTrace {
            iteration,
            relative_latent_change: latent_change,
            objective: Some(candidate_objective),
            relative_objective_decrease: Some(objective_decrease),
            scaled_gradient_rms: Some(stationarity.0),
            scaled_gradient_max: Some(stationarity.1),
            damping: Some(damping),
            rejected_steps: rejected,
            linear_solver_iterations: Some(linear_iterations),
            elapsed_seconds: Some(started.elapsed().as_secs_f64()),
        });
        params = candidate;
        objective = candidate_objective;
        last_step_small = latent_change <= input.tolerance && objective_decrease <= input.tolerance;
        normal = problem.normal_equations(&params);
        stationarity = problem.scaled_gradient(&params, &normal);
        if iteration == input.max_iterations && last_step_small && stationarity.0 <= input.tolerance
        {
            stop_reason = FoundationRtHarmonizationStopReason::Converged;
        }
    }

    let models = graph
        .sources
        .iter()
        .enumerate()
        .map(|(s, source)| {
            (
                source.clone(),
                AffineRawFromLatent {
                    slope: params.a[s],
                    intercept: params.b[s],
                },
            )
        })
        .collect();
    let residual_scales = graph
        .sources
        .iter()
        .cloned()
        .zip(input.sigma.iter().copied())
        .collect();
    Ok(JointFitOutput {
        models,
        iterations,
        converged: stop_reason == FoundationRtHarmonizationStopReason::Converged,
        stop_reason,
        trace,
        residual_scales,
        final_objective: objective,
        final_scaled_gradient_rms: stationarity.0,
        final_scaled_gradient_max: stationarity.1,
        final_newton_check: newton_check,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocked_cholesky_matches_reference_solve() {
        let n = 150;
        let mut matrix = vec![0.0f64; n * n];
        let mut state = 7u64;
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 11) as f64) / ((1u64 << 53) as f64) - 0.5
        };
        let m: Vec<f64> = (0..n * n).map(|_| next()).collect();
        for i in 0..n {
            for j in 0..n {
                let mut v: f64 = (0..n).map(|k| m[i * n + k] * m[j * n + k]).sum();
                if i == j {
                    v += 1.0;
                }
                matrix[i * n + j] = v;
            }
        }
        let original = matrix.clone();
        let x_true: Vec<f64> = (0..n).map(|i| (i as f64).sin()).collect();
        let rhs: Vec<f64> = (0..n)
            .map(|i| (0..n).map(|j| original[i * n + j] * x_true[j]).sum())
            .collect();
        assert!(cholesky_in_place(&mut matrix, n));
        let x = cholesky_solve(&matrix, n, &rhs);
        for (a, b) in x.iter().zip(&x_true) {
            assert!((a - b).abs() < 1.0e-8, "{a} vs {b}");
        }
    }

    fn dense_operator(matrix: Vec<f64>, n: usize) -> impl Fn(&[f64]) -> Vec<f64> {
        move |x: &[f64]| {
            (0..n)
                .map(|i| (0..n).map(|j| matrix[i * n + j] * x[j]).sum())
                .collect()
        }
    }

    fn spd_fixture(n: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let mut state = 11u64;
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 11) as f64) / ((1u64 << 53) as f64) - 0.5
        };
        let m: Vec<f64> = (0..n * n).map(|_| next()).collect();
        let mut matrix = vec![0.0f64; n * n];
        for i in 0..n {
            for j in 0..n {
                matrix[i * n + j] = (0..n).map(|k| m[i * n + k] * m[j * n + k]).sum::<f64>()
                    + if i == j { 0.05 } else { 0.0 };
            }
        }
        let x_true: Vec<f64> = (0..n).map(|i| (i as f64 * 0.7).cos()).collect();
        let rhs = (0..n)
            .map(|i| (0..n).map(|j| matrix[i * n + j] * x_true[j]).sum())
            .collect();
        (matrix, rhs, x_true)
    }

    #[test]
    fn pcg_solves_spd_system_and_verifies_true_residual() {
        let n = 60;
        let (matrix, rhs, x_true) = spd_fixture(n);
        let diagonal: Vec<f64> = (0..n).map(|i| matrix[i * n + i]).collect();
        let apply = dense_operator(matrix, n);
        let precondition =
            |r: &[f64]| -> Vec<f64> { r.iter().zip(&diagonal).map(|(v, d)| v / d).collect() };
        let (x, iterations) =
            preconditioned_conjugate_gradient(&apply, &precondition, &rhs, 10 * n, 1.0e-10)
                .unwrap();
        assert!(iterations > 0);
        let ax = apply(&x);
        let residual: f64 = rhs
            .iter()
            .zip(&ax)
            .map(|(b, v)| (b - v).powi(2))
            .sum::<f64>();
        assert!(residual.sqrt() <= 1.0e-10 * dot(&rhs, &rhs).sqrt());
        for (a, b) in x.iter().zip(&x_true) {
            assert!((a - b).abs() < 1.0e-6, "{a} vs {b}");
        }
    }

    #[test]
    fn newton_check_rejects_negative_nonfinite_or_large_values() {
        assert!(newton_check_passes(5.0e-7, 2.0e-7, 1.0e-6));
        assert!(newton_check_passes(0.0, 0.0, 1.0e-6));
        assert!(!newton_check_passes(5.0e-7, -1.0e-9, 1.0e-6));
        assert!(!newton_check_passes(5.0e-7, f64::NAN, 1.0e-6));
        assert!(!newton_check_passes(f64::NAN, 1.0e-9, 1.0e-6));
        assert!(!newton_check_passes(2.0e-6, 1.0e-9, 1.0e-6));
        assert!(!newton_check_passes(5.0e-7, 2.0e-6, 1.0e-6));
    }

    #[test]
    fn pcg_rejects_iteration_cap_exhaustion() {
        let n = 60;
        let (matrix, rhs, _) = spd_fixture(n);
        let apply = dense_operator(matrix, n);
        let identity = |r: &[f64]| r.to_vec();
        assert!(preconditioned_conjugate_gradient(&apply, &identity, &rhs, 3, 1.0e-10).is_none());
    }

    #[test]
    fn pcg_rejects_indefinite_operator_nonspd_preconditioner_and_nonfinite_input() {
        let indefinite = dense_operator(vec![1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0], 3);
        let identity = |r: &[f64]| r.to_vec();
        assert!(preconditioned_conjugate_gradient(
            &indefinite,
            &identity,
            &[0.0, 1.0, 0.0],
            50,
            1.0e-10
        )
        .is_none());
        let spd = dense_operator(vec![2.0, 0.0, 0.0, 3.0], 2);
        let negative = |r: &[f64]| r.iter().map(|v| -v).collect::<Vec<_>>();
        assert!(
            preconditioned_conjugate_gradient(&spd, &negative, &[1.0, 1.0], 50, 1.0e-10).is_none()
        );
        assert!(
            preconditioned_conjugate_gradient(&spd, &identity, &[f64::NAN, 1.0], 50, 1.0e-10)
                .is_none()
        );
        let nan_operator = |x: &[f64]| x.iter().map(|_| f64::NAN).collect::<Vec<_>>();
        assert!(preconditioned_conjugate_gradient(
            &nan_operator,
            &identity,
            &[1.0, 1.0],
            50,
            1.0e-10
        )
        .is_none());
    }

    #[test]
    fn cholesky_rejects_indefinite_matrix() {
        let mut matrix = vec![1.0, 2.0, 2.0, 1.0];
        assert!(!cholesky_in_place(&mut matrix, 2));
    }

    // ---- Derivative and quadratic-model checks on an explicit small problem. ----
    // Parameter order: [a_0, b_0, a_1, b_1, ..., z_0, z_1, ...].

    const CURVATURES: [ModelCurvature; 2] =
        [ModelCurvature::ExactNewton, ModelCurvature::IrlsGaussNewton];

    fn derivative_fixture() -> (ObservationGraph, Vec<f64>, Params) {
        let mut state = 11u64;
        let mut next = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 11) as f64) / ((1u64 << 53) as f64)
        };
        let truth_a = [1.0, 1.3, 0.8, 1.1];
        let truth_b = [0.0, 5.0, -3.0, 2.0];
        let mut train = AggregatedRt::new();
        for s in 0..4 {
            let mut peptides = BTreeMap::new();
            for p in 0..12usize {
                if (s + p) % 5 == 4 {
                    continue;
                }
                let z = p as f64 * 3.0 - 15.0;
                let mut y = truth_a[s] * z + truth_b[s] + 0.3 * (next() - 0.5);
                if (s * 7 + p) % 6 == 0 {
                    y += 12.0 * (next() - 0.3);
                }
                peptides.insert(format!("p{p:02}"), y);
            }
            train.insert(format!("s{s}"), peptides);
        }
        let sources: Vec<String> = (0..4).map(|s| format!("s{s}")).collect();
        let graph = ObservationGraph::build(&train, &sources).unwrap();
        let sigma = vec![0.5, 0.8, 0.4, 0.7];
        // Away from the optimum, so residuals span the quadratic and linear-tail regimes.
        let params = Params {
            a: vec![0.9, 1.2, 0.95, 1.0],
            b: vec![0.5, 4.0, -2.0, 1.0],
            z: (0..graph.peptides.len())
                .map(|p| p as f64 * 3.1 - 14.0 + 0.2 * (next() - 0.5))
                .collect(),
        };
        (graph, sigma, params)
    }

    fn problem<'a>(
        graph: &'a ObservationGraph,
        sigma: &[f64],
        curvature: ModelCurvature,
        schur: SchurSolve,
    ) -> Problem<'a> {
        Problem {
            graph,
            sigma: sigma.to_vec(),
            delta: 1.5,
            schur,
            curvature,
        }
    }

    fn flat(params: &Params) -> Vec<f64> {
        let mut out = Vec::new();
        for s in 0..params.a.len() {
            out.push(params.a[s]);
            out.push(params.b[s]);
        }
        out.extend(&params.z);
        out
    }

    fn unflat(values: &[f64], n_sources: usize) -> Params {
        Params {
            a: (0..n_sources).map(|s| values[2 * s]).collect(),
            b: (0..n_sources).map(|s| values[2 * s + 1]).collect(),
            z: values[2 * n_sources..].to_vec(),
        }
    }

    fn gradient_vector(normal: &NormalEquations) -> Vec<f64> {
        let mut out: Vec<f64> = normal.source_gradient.iter().flatten().copied().collect();
        out.extend(&normal.peptide_gradient);
        out
    }

    /// Dense undamped model Hessian assembled from the solver's normal-equation blocks.
    fn model_hessian(graph: &ObservationGraph, normal: &NormalEquations) -> (Vec<f64>, usize) {
        let ns = graph.sources.len();
        let n = 2 * ns + graph.peptides.len();
        let mut h = vec![0.0f64; n * n];
        for (s, block) in normal.source_hessian.iter().enumerate() {
            let i = 2 * s;
            h[i * n + i] = block[0];
            h[i * n + i + 1] = block[1];
            h[(i + 1) * n + i] = block[1];
            h[(i + 1) * n + i + 1] = block[2];
        }
        for (p, &v) in normal.peptide_hessian.iter().enumerate() {
            h[(2 * ns + p) * (n + 1)] = v;
        }
        for (obs, w) in normal.obs_cross.iter().enumerate() {
            let i = 2 * graph.obs_source[obs];
            let j = 2 * ns + graph.obs_peptide[obs];
            h[i * n + j] += w[0];
            h[j * n + i] += w[0];
            h[(i + 1) * n + j] += w[1];
            h[j * n + i + 1] += w[1];
        }
        (h, n)
    }

    /// Eigenvalues of a small symmetric matrix by cyclic Jacobi rotations (ascending).
    fn symmetric_eigenvalues(matrix: &[f64], n: usize) -> Vec<f64> {
        let mut a = matrix.to_vec();
        for _ in 0..100 {
            let off: f64 = (0..n)
                .flat_map(|i| (0..n).filter(move |&j| j != i).map(move |j| (i, j)))
                .map(|(i, j)| a[i * n + j] * a[i * n + j])
                .sum();
            if off < 1.0e-26 {
                break;
            }
            for p in 0..n {
                for q in p + 1..n {
                    let apq = a[p * n + q];
                    if apq.abs() < 1.0e-300 {
                        continue;
                    }
                    let theta = (a[q * n + q] - a[p * n + p]) / (2.0 * apq);
                    let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                    let t = if theta == 0.0 { 1.0 } else { t };
                    let c = 1.0 / (t * t + 1.0).sqrt();
                    let s = t * c;
                    for k in 0..n {
                        let akp = a[k * n + p];
                        let akq = a[k * n + q];
                        a[k * n + p] = c * akp - s * akq;
                        a[k * n + q] = s * akp + c * akq;
                    }
                    for k in 0..n {
                        let apk = a[p * n + k];
                        let aqk = a[q * n + k];
                        a[p * n + k] = c * apk - s * aqk;
                        a[q * n + k] = s * apk + c * aqk;
                    }
                }
            }
        }
        let mut eig: Vec<f64> = (0..n).map(|i| a[i * n + i]).collect();
        eig.sort_by(f64::total_cmp);
        eig
    }

    fn max_abs(values: &[f64]) -> f64 {
        values.iter().fold(0.0f64, |m, v| m.max(v.abs()))
    }

    fn mat_vec(h: &[f64], n: usize, x: &[f64]) -> Vec<f64> {
        (0..n).map(|i| dot(&h[i * n..(i + 1) * n], x)).collect()
    }

    #[test]
    fn fixture_residuals_span_quadratic_and_tail_regimes() {
        let (graph, sigma, params) = derivative_fixture();
        let u: Vec<f64> = (0..graph.observations())
            .map(|obs| {
                let s = graph.obs_source[obs];
                let p = graph.obs_peptide[obs];
                (graph.obs_value[obs] - params.a[s] * params.z[p] - params.b[s]) / sigma[s]
            })
            .collect();
        let inside = u.iter().filter(|v| v.abs() < 1.5).count();
        let tail = u.iter().filter(|v| v.abs() > 4.5).count();
        eprintln!(
            "fixture: obs={} |u|<delta={inside} |u|>3delta={tail}",
            u.len()
        );
        assert!(inside >= 5 && tail >= 5, "inside {inside}, tail {tail}");
    }

    #[test]
    fn analytic_gradient_matches_central_finite_differences_for_both_curvatures() {
        let (graph, sigma, params) = derivative_fixture();
        let ns = graph.sources.len();
        let x = flat(&params);
        let mut reference: Option<(u64, Vec<u64>)> = None;
        for curvature in CURVATURES {
            let problem = problem(&graph, &sigma, curvature, SchurSolve::DenseCholesky);
            let normal = problem.normal_equations(&params);
            let g = gradient_vector(&normal);
            let mut max_error = 0.0f64;
            for i in 0..x.len() {
                let h = 1.0e-6 * x[i].abs().max(1.0);
                let (mut plus, mut minus) = (x.clone(), x.clone());
                plus[i] += h;
                minus[i] -= h;
                let fd = (problem.objective(&unflat(&plus, ns))
                    - problem.objective(&unflat(&minus, ns)))
                    / (2.0 * h);
                max_error = max_error.max((fd - g[i]).abs());
            }
            let relative = max_error / max_abs(&g);
            eprintln!(
                "FD gradient [{curvature:?}]: n={} max|g|={:.4e} max|fd-g|={max_error:.3e} rel={relative:.3e}",
                x.len(),
                max_abs(&g)
            );
            assert!(
                relative < 1.0e-7,
                "{curvature:?}: relative gradient error {relative:e}"
            );
            // Objective and gradient do not depend on the model curvature (bitwise).
            let key = (
                problem.objective(&params).to_bits(),
                g.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            );
            match &reference {
                None => reference = Some(key),
                Some(previous) => assert_eq!(previous, &key, "objective/gradient changed"),
            }
        }
    }

    #[test]
    fn exact_model_hessian_matches_central_finite_differences_of_gradient() {
        let (graph, sigma, params) = derivative_fixture();
        let ns = graph.sources.len();
        let x = flat(&params);
        let exact = problem(
            &graph,
            &sigma,
            ModelCurvature::ExactNewton,
            SchurSolve::DenseCholesky,
        );
        let normal = exact.normal_equations(&params);
        // The singular-block IRLS fallback must not be active, or this would not test rho''.
        for (h, w) in normal.source_hessian.iter().zip(&normal.source_irls) {
            assert_ne!(h, w);
        }
        let (h_exact, n) = model_hessian(&graph, &normal);
        let h_irls = {
            let irls = problem(
                &graph,
                &sigma,
                ModelCurvature::IrlsGaussNewton,
                SchurSolve::DenseCholesky,
            );
            model_hessian(&graph, &irls.normal_equations(&params)).0
        };
        let mut fd = vec![0.0f64; n * n];
        for j in 0..n {
            let h = 1.0e-5 * x[j].abs().max(1.0);
            let (mut plus, mut minus) = (x.clone(), x.clone());
            plus[j] += h;
            minus[j] -= h;
            let gp = gradient_vector(&exact.normal_equations(&unflat(&plus, ns)));
            let gm = gradient_vector(&exact.normal_equations(&unflat(&minus, ns)));
            for i in 0..n {
                fd[i * n + j] = (gp[i] - gm[i]) / (2.0 * h);
            }
        }
        let scale = max_abs(&fd);
        let exact_error = max_abs(
            &fd.iter()
                .zip(&h_exact)
                .map(|(a, b)| a - b)
                .collect::<Vec<_>>(),
        );
        let irls_gap = max_abs(
            &fd.iter()
                .zip(&h_irls)
                .map(|(a, b)| a - b)
                .collect::<Vec<_>>(),
        );
        let asymmetry = (0..n)
            .flat_map(|i| (0..n).map(move |j| (i, j)))
            .map(|(i, j)| (h_exact[i * n + j] - h_exact[j * n + i]).abs())
            .fold(0.0f64, f64::max);
        eprintln!(
            "FD Hessian: n={n} max|H_fd|={scale:.4e} max|H_exact-H_fd|={exact_error:.3e} (rel {:.3e}); max|H_irls-H_fd|={irls_gap:.3e} (rel {:.3e}); asym={asymmetry:.1e}",
            exact_error / scale,
            irls_gap / scale
        );
        assert!(exact_error / scale < 1.0e-6, "exact Hessian relative error");
        assert!(
            irls_gap / scale > 1.0e-3,
            "fixture must distinguish the two models"
        );
        assert_eq!(asymmetry, 0.0);
    }

    #[test]
    fn irls_model_matrix_is_j_transpose_w_j_and_positive_semidefinite() {
        let (graph, sigma, params) = derivative_fixture();
        let ns = graph.sources.len();
        let irls = problem(
            &graph,
            &sigma,
            ModelCurvature::IrlsGaussNewton,
            SchurSolve::DenseCholesky,
        );
        let (h, n) = model_hessian(&graph, &irls.normal_equations(&params));
        // Independent assembly: sum_i w_i J_i J_i^T, J_i = d r_i / d theta, w_i = psi(u)/(u sigma^2).
        let mut jtwj = vec![0.0f64; n * n];
        for obs in 0..graph.observations() {
            let s = graph.obs_source[obs];
            let p = graph.obs_peptide[obs];
            let r = graph.obs_value[obs] - params.a[s] * params.z[p] - params.b[s];
            let u = r / sigma[s];
            let weight = 1.0 / (1.0 + (u / 1.5).powi(2)).sqrt() / (sigma[s] * sigma[s]);
            assert!(weight > 0.0 && weight.is_finite());
            let entries = [
                (2 * s, -params.z[p]),
                (2 * s + 1, -1.0),
                (2 * ns + p, -params.a[s]),
            ];
            for &(i, ji) in &entries {
                for &(j, jj) in &entries {
                    jtwj[i * n + j] += weight * ji * jj;
                }
            }
        }
        let error = max_abs(&h.iter().zip(&jtwj).map(|(a, b)| a - b).collect::<Vec<_>>());
        let eig = symmetric_eigenvalues(&h, n);
        let exact = problem(
            &graph,
            &sigma,
            ModelCurvature::ExactNewton,
            SchurSolve::DenseCholesky,
        );
        let exact_eig = symmetric_eigenvalues(
            &model_hessian(&graph, &exact.normal_equations(&params)).0,
            n,
        );
        let top = *eig.last().unwrap();
        let near_zero = eig.iter().filter(|v| v.abs() <= 1.0e-10 * top).count();
        eprintln!(
            "IRLS J^T W J: max|H-JtWJ|={error:.3e} eig min={:.3e} 2nd={:.3e} 3rd={:.3e} max={top:.3e} near-zero(gauge)={near_zero}; exact-Newton eig min={:.3e}",
            eig[0], eig[1], eig[2], exact_eig[0]
        );
        assert!(error <= 1.0e-12 * max_abs(&jtwj), "IRLS matrix != J^T W J");
        assert!(eig[0] >= -1.0e-10 * top, "IRLS model not PSD: {}", eig[0]);
        // Exactly the two latent gauge directions are null; all others are positive.
        assert_eq!(near_zero, 2);
        assert!(eig[2] > 1.0e-6 * top);
        // Quadratic form check with random directions.
        let mut state = 3u64;
        for _ in 0..50 {
            let v: Vec<f64> = (0..n)
                .map(|_| {
                    state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                    ((state >> 11) as f64) / ((1u64 << 53) as f64) - 0.5
                })
                .collect();
            assert!(dot(&v, &mat_vec(&h, n, &v)) >= -1.0e-12 * top * dot(&v, &v));
        }
    }

    #[test]
    fn lm_step_solves_damped_system_and_predicted_decrease_matches_direct_quadratic() {
        let (graph, sigma, params) = derivative_fixture();
        let x = flat(&params);
        for curvature in CURVATURES {
            for schur in [SchurSolve::DenseCholesky, SchurSolve::ConjugateGradient] {
                let problem = problem(&graph, &sigma, curvature, schur);
                let normal = problem.normal_equations(&params);
                let g = gradient_vector(&normal);
                let (h, n) = model_hessian(&graph, &normal);
                let mut d: Vec<f64> = normal
                    .source_irls
                    .iter()
                    .flat_map(|b| [b[0].max(f64::MIN_POSITIVE), b[2].max(f64::MIN_POSITIVE)])
                    .collect();
                d.extend(normal.peptide_irls.iter().map(|v| v.max(f64::MIN_POSITIVE)));
                let f0 = problem.objective(&params);
                for damping in [1.0e-3, 1.0e-1, 1.0] {
                    let Some((candidate, predicted, _)) =
                        problem.damped_step(&params, &normal, damping)
                    else {
                        assert_eq!(
                            curvature,
                            ModelCurvature::ExactNewton,
                            "IRLS step must exist"
                        );
                        eprintln!("step [{curvature:?} {schur:?} lambda={damping}]: damped exact model not PD, step declined");
                        continue;
                    };
                    let step: Vec<f64> = flat(&candidate)
                        .iter()
                        .zip(&x)
                        .map(|(a, b)| a - b)
                        .collect();
                    // (H + lambda D) h = -g
                    let hv = mat_vec(&h, n, &step);
                    let residual: Vec<f64> = (0..n)
                        .map(|i| hv[i] + damping * d[i] * step[i] + g[i])
                        .collect();
                    let solve_error = max_abs(&residual) / max_abs(&g);
                    let direct = -(dot(&g, &step) + 0.5 * dot(&step, &hv));
                    let predicted_error = (predicted - direct).abs() / direct.abs();
                    let actual = f0 - problem.objective(&candidate);
                    eprintln!(
                        "step [{curvature:?} {schur:?} lambda={damping}]: |(H+lD)h+g|/|g|={solve_error:.2e} pred={predicted:.6e} direct={direct:.6e} rel={predicted_error:.2e} actual={actual:.6e} gain={:.4}",
                        actual / predicted
                    );
                    let tolerance = match schur {
                        SchurSolve::DenseCholesky => 1.0e-10,
                        SchurSolve::ConjugateGradient => 1.0e-6,
                    };
                    assert!(
                        solve_error < tolerance,
                        "damped system residual {solve_error:e}"
                    );
                    assert!(
                        predicted_error < tolerance,
                        "predicted decrease mismatch {predicted_error:e}"
                    );
                    if curvature == ModelCurvature::IrlsGaussNewton {
                        assert!(predicted > 0.0);
                    }
                }
            }
        }
    }

    #[test]
    fn exact_model_is_second_order_accurate_and_irls_model_first_order() {
        // Taylor remainder e(t) = |F(x + t d) - F(x) - t g.d - t^2/2 d'Hd| along a fixed direction:
        // O(t^3) for the exact Hessian, O(t^2) for the IRLS model.
        let (graph, sigma, params) = derivative_fixture();
        let ns = graph.sources.len();
        let x = flat(&params);
        let direction: Vec<f64> = (0..x.len())
            .map(|i| ((i * 37 % 11) as f64 - 5.0) / 5.0)
            .collect();
        for curvature in CURVATURES {
            let problem = problem(&graph, &sigma, curvature, SchurSolve::DenseCholesky);
            let normal = problem.normal_equations(&params);
            let g = gradient_vector(&normal);
            let (h, n) = model_hessian(&graph, &normal);
            let f0 = problem.objective(&params);
            let slope = dot(&g, &direction);
            let curvature_term = dot(&direction, &mat_vec(&h, n, &direction));
            let remainder = |t: f64| {
                let moved: Vec<f64> = x.iter().zip(&direction).map(|(a, b)| a + t * b).collect();
                (problem.objective(&unflat(&moved, ns))
                    - f0
                    - t * slope
                    - 0.5 * t * t * curvature_term)
                    .abs()
            };
            let (e1, e2) = (remainder(1.0e-2), remainder(1.0e-3));
            let ratio = e2 / e1;
            eprintln!(
                "Taylor [{curvature:?}]: e(1e-2)={e1:.3e} e(1e-3)={e2:.3e} ratio={ratio:.3e}"
            );
            match curvature {
                ModelCurvature::ExactNewton => assert!(ratio < 3.0e-3, "not third-order: {ratio}"),
                ModelCurvature::IrlsGaussNewton => assert!(ratio > 3.0e-3, "unexpectedly exact"),
            }
        }
    }
}
