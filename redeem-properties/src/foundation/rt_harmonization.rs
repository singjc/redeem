//! Train-only cross-source retention-time harmonization.
//!
//! Public spectral libraries frequently expose fields named normalized RT/iRT that are only
//! normalized within the producing workflow. Their numerical coordinates are therefore not
//! guaranteed to be interchangeable across sources. This module fits one robust affine map per
//! source from shared TRAIN-partition peptidoforms while preserving the raw source-native label.
//!
//! The portable peptide RT head should predict the harmonized latent coordinate. Source-specific
//! transforms are target semantics/provenance only and are never injected into the peptide encoder.

use super::{
    FoundationBenchmarkManifest, FoundationPartition, FoundationRecordProvenance,
    FoundationTrainingRecord,
};
use anyhow::{anyhow, Result};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

mod joint_fit;
#[cfg(test)]
mod synthetic_tests;

pub use joint_fit::{FoundationRtHarmonizationIterationTrace, FoundationRtHarmonizationStopReason};

/// Versioned estimator/solver used to fit RT harmonization transforms.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FoundationRtHarmonizationAlgorithm {
    /// v0136 heuristic (default, unchanged): alternate per-source Huber IRLS with the residual
    /// MAD re-estimated inside every IRLS step and a per-peptide median of inverse affine
    /// estimates. It minimizes no single objective; its stop rule is relative latent change only.
    #[default]
    LegacyAlternatingMedianV0136,
    /// Explicit objective: joint fixed-scale pseudo-Huber M-estimation of all source affine maps
    /// and latent peptide RTs, solved by monotone Levenberg-Marquardt with Schur elimination.
    /// See the `joint_fit` module docs for the objective, references and stop criterion.
    JointPseudoHuberFixedScaleLmV1,
}

impl FoundationRtHarmonizationAlgorithm {
    /// Whether this is the legacy default.
    pub fn is_legacy(&self) -> bool {
        *self == Self::LegacyAlternatingMedianV0136
    }

    /// Stable provenance identifier.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::LegacyAlternatingMedianV0136 => "legacy_alternating_median_v0136",
            Self::JointPseudoHuberFixedScaleLmV1 => "joint_pseudo_huber_fixed_scale_lm_v1",
        }
    }
}

/// Model curvature of the versioned joint solver's Levenberg-Marquardt quadratic model.
///
/// Both strategies minimize the same objective with the same exact gradient and accept a step
/// only on measured objective decrease; they differ only in the step-generating model Hessian.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FoundationRtModelCurvature {
    /// Exact loss curvature `rho''` plus the bilinear full-Newton cross term (may be indefinite).
    #[default]
    ExactNewton,
    /// Gauss-Newton `J^T W J` with IRLS weights `W = psi(u) / (u sigma^2) > 0` (positive
    /// semidefinite; no `-psi` cross term). IRLS weights give the classical quadratic
    /// majorizer of the loss in residual space (Huber 1981, sec. 7.8; Holland & Welsch 1977).
    IrlsGaussNewton,
}

impl FoundationRtModelCurvature {
    /// Whether this is the default.
    pub fn is_exact_newton(&self) -> bool {
        *self == Self::ExactNewton
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::ExactNewton => "exact_newton",
            Self::IrlsGaussNewton => "irls_gauss_newton",
        }
    }
}

/// Reduced (Schur complement) linear solver for the versioned joint solver.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FoundationRtSchurSolver {
    /// Dense exact Cholesky up to 2048 fitted sources, matrix-free PCG above.
    #[default]
    Auto,
    /// Dense exact Cholesky: O(sum_p k_p^2) assembly and O(S^3) factorization, O(S^2) memory.
    DenseCholesky,
    /// Matrix-free block-Jacobi preconditioned conjugate gradients, O(observations) per
    /// iteration and O(S + observations) memory.
    ConjugateGradient,
}

impl FoundationRtSchurSolver {
    /// Whether this is the default.
    pub fn is_auto(&self) -> bool {
        *self == Self::Auto
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::DenseCholesky => "dense_cholesky",
            Self::ConjugateGradient => "conjugate_gradient",
        }
    }
}

/// Source-native RT -> common latent RT affine transform.
///
/// `harmonized = scale * source_native + offset`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FoundationRtHarmonizationTransform {
    /// Positive multiplicative scale from source-native RT to the common latent coordinate.
    pub scale: f64,
    /// Additive offset from source-native RT to the common latent coordinate.
    pub offset: f64,
    /// Stable fit identifier shared by all transforms produced in one calibration.
    pub calibration_id: String,
}

impl FoundationRtHarmonizationTransform {
    /// Validate transform parameters.
    pub fn validate(&self) -> Result<()> {
        if !(self.scale > 0.0 && self.scale.is_finite()) {
            anyhow::bail!("RT harmonization scale must be positive and finite");
        }
        if !self.offset.is_finite() {
            anyhow::bail!("RT harmonization offset must be finite");
        }
        if self.calibration_id.trim().is_empty() {
            anyhow::bail!("RT harmonization calibration_id cannot be empty");
        }
        Ok(())
    }

    /// Map source-native RT to the common latent coordinate.
    pub fn harmonize(&self, source_native: f32) -> Option<f32> {
        if !source_native.is_finite() {
            return None;
        }
        let value = self.scale * f64::from(source_native) + self.offset;
        let value = value as f32;
        value.is_finite().then_some(value)
    }

    /// Map a common-latent RT prediction back to the source-native coordinate.
    pub fn source_native(&self, harmonized: f32) -> Option<f32> {
        if !harmonized.is_finite() {
            return None;
        }
        let value = (f64::from(harmonized) - self.offset) / self.scale;
        let value = value as f32;
        value.is_finite().then_some(value)
    }
}

/// Robust train-only calibration controls.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct FoundationRtHarmonizationFitConfig {
    /// Minimum shared TRAIN peptidoforms required to connect two sources in the overlap graph.
    pub min_pair_overlap: usize,
    /// Minimum shared TRAIN peptidoforms required for each fitted source.
    pub min_source_shared_peptides: usize,
    /// Maximum alternating robust-regression iterations.
    pub max_iterations: usize,
    /// Relative latent-coordinate convergence threshold.
    pub convergence_tolerance: f64,
    /// Huber transition in robust residual-scale units.
    pub huber_delta: f64,
    /// Number of IRLS updates for each per-source affine regression.
    pub irls_iterations: usize,
    /// Human-readable center of the final common latent RT coordinate.
    pub canonical_center: f64,
    /// Robust standard-deviation unit of the final common latent RT coordinate.
    pub canonical_scale: f64,
    /// Estimator/solver version. Defaults to the legacy v0136 heuristic for compatibility; the
    /// default is not serialized so legacy fit outputs stay byte-identical.
    #[serde(skip_serializing_if = "FoundationRtHarmonizationAlgorithm::is_legacy")]
    pub algorithm: FoundationRtHarmonizationAlgorithm,
    /// Reduced linear solver of the versioned joint solver (ignored by the legacy algorithm).
    #[serde(skip_serializing_if = "FoundationRtSchurSolver::is_auto")]
    pub schur_solver: FoundationRtSchurSolver,
    /// Model curvature of the versioned joint solver (rejected for the legacy algorithm).
    #[serde(skip_serializing_if = "FoundationRtModelCurvature::is_exact_newton")]
    pub model_curvature: FoundationRtModelCurvature,
}

impl Default for FoundationRtHarmonizationFitConfig {
    fn default() -> Self {
        Self {
            min_pair_overlap: 10,
            min_source_shared_peptides: 25,
            max_iterations: 50,
            convergence_tolerance: 1.0e-6,
            huber_delta: 1.5,
            irls_iterations: 8,
            canonical_center: 50.0,
            canonical_scale: 25.0,
            algorithm: FoundationRtHarmonizationAlgorithm::default(),
            schur_solver: FoundationRtSchurSolver::default(),
            model_curvature: FoundationRtModelCurvature::default(),
        }
    }
}

impl FoundationRtHarmonizationFitConfig {
    /// Validate numerical controls.
    pub fn validate(&self) -> Result<()> {
        if self.min_pair_overlap == 0 || self.min_source_shared_peptides < 2 {
            anyhow::bail!("RT harmonization overlap thresholds must be positive");
        }
        if self.max_iterations == 0 || self.irls_iterations == 0 {
            anyhow::bail!("RT harmonization iteration counts must be positive");
        }
        if !(self.convergence_tolerance > 0.0 && self.convergence_tolerance.is_finite()) {
            anyhow::bail!("RT harmonization convergence_tolerance must be positive and finite");
        }
        if !(self.huber_delta > 0.0 && self.huber_delta.is_finite()) {
            anyhow::bail!("RT harmonization huber_delta must be positive and finite");
        }
        if self.algorithm == FoundationRtHarmonizationAlgorithm::LegacyAlternatingMedianV0136
            && !self.model_curvature.is_exact_newton()
        {
            anyhow::bail!(
                "RT harmonization model_curvature applies only to the versioned joint solver"
            );
        }
        if !self.canonical_center.is_finite()
            || !(self.canonical_scale > 0.0 && self.canonical_scale.is_finite())
        {
            anyhow::bail!(
                "RT harmonization canonical center/scale must be finite with positive scale"
            );
        }
        Ok(())
    }
}

/// Cross-source consistency on one benchmark partition.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct FoundationRtCrossSourceConsistency {
    /// Peptidoforms observed with finite RT in at least two fitted sources.
    pub shared_peptidoforms: usize,
    /// Source-peptidoform observations contributing after within-source aggregation.
    pub observations: usize,
    /// Mean absolute deviation from the per-peptidoform cross-source median.
    pub mean_absolute_deviation: Option<f64>,
    /// Root mean squared deviation from the per-peptidoform cross-source median.
    pub root_mean_squared_deviation: Option<f64>,
}

/// Per-source fit/audit information.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FoundationRtSourceCalibrationSummary {
    /// Source identifier.
    pub source_id: String,
    /// TRAIN RT-labelled records before within-source peptidoform aggregation.
    pub train_rt_records: usize,
    /// Distinct TRAIN peptidoforms carrying RT in this source.
    pub train_rt_peptidoforms: usize,
    /// Distinct TRAIN peptidoforms shared with at least one fitted source.
    pub shared_train_peptidoforms: usize,
    /// Source-native median on the shared TRAIN overlap used for initialization/audit.
    pub source_native_median: f64,
    /// Robust source-native scale on the shared TRAIN overlap.
    pub source_native_robust_scale: f64,
    /// Learned source-native -> latent transform.
    pub transform: FoundationRtHarmonizationTransform,
}

/// Complete train-only RT harmonization fit.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FoundationRtHarmonizationFitResult {
    /// Stable fit identifier.
    pub calibration_id: String,
    /// Fit configuration.
    pub config: FoundationRtHarmonizationFitConfig,
    /// Number of alternating updates performed.
    pub iterations: usize,
    /// Whether the latent coordinate met the convergence threshold.
    pub converged: bool,
    /// Sources carrying RT labels in the materialized TRAIN partition.
    pub rt_labelled_sources: Vec<String>,
    /// Connected RT sources included in the fit.
    pub fitted_sources: Vec<String>,
    /// Per-source transforms and audit statistics.
    pub sources: BTreeMap<String, FoundationRtSourceCalibrationSummary>,
    /// Distribution-only source standardization consistency on TRAIN.
    pub train_distribution_baseline: FoundationRtCrossSourceConsistency,
    /// Learned overlap-based consistency on TRAIN.
    pub train_harmonized: FoundationRtCrossSourceConsistency,
    /// Distribution-only source standardization consistency on VALIDATION.
    pub validation_distribution_baseline: FoundationRtCrossSourceConsistency,
    /// Learned overlap-based consistency on VALIDATION.
    pub validation_harmonized: FoundationRtCrossSourceConsistency,
    /// TRAIN-only solver diagnostics (absent in results written before this field existed).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub diagnostics: Option<FoundationRtHarmonizationDiagnostics>,
}

/// Specification and TRAIN support of the v1 fixed preliminary per-source residual scales.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FoundationRtPreliminaryScaleSummary {
    /// Scale specification identifier (also hashed into the calibration id).
    pub method: String,
    /// Fewest deleted residuals behind any source's scale.
    pub min_source_observations: usize,
    /// Median deleted residuals per source.
    pub median_source_observations: usize,
    /// Median over sources of the fraction of deleted residuals referenced by a single other
    /// source (two-source peptides; these residuals carry both sources' noise).
    pub median_single_reference_fraction: f64,
    /// Max over sources of that fraction.
    pub max_single_reference_fraction: f64,
    /// Sources where more than half of the deleted residuals have a single reference.
    pub majority_single_reference_sources: usize,
    /// Sources whose MAD fell below the relative floor (floor used as fallback).
    pub floored_sources: Vec<String>,
}

fn preliminary_scale_summary(
    sources: &[String],
    support: &[joint_fit::PreliminaryScaleSupport],
) -> FoundationRtPreliminaryScaleSummary {
    let mut observations: Vec<usize> = support.iter().map(|s| s.observations).collect();
    observations.sort_unstable();
    let mut fractions: Vec<f64> = support
        .iter()
        .map(|s| s.single_reference_observations as f64 / s.observations.max(1) as f64)
        .collect();
    fractions.sort_by(f64::total_cmp);
    FoundationRtPreliminaryScaleSummary {
        method: joint_fit::PRELIMINARY_SCALE_METHOD.to_string(),
        min_source_observations: observations.first().copied().unwrap_or(0),
        median_source_observations: observations
            .get(observations.len() / 2)
            .copied()
            .unwrap_or(0),
        median_single_reference_fraction: fractions
            .get(fractions.len() / 2)
            .copied()
            .unwrap_or(0.0),
        max_single_reference_fraction: fractions.last().copied().unwrap_or(0.0),
        majority_single_reference_sources: fractions.iter().filter(|&&f| f > 0.5).count(),
        floored_sources: sources
            .iter()
            .zip(support)
            .filter(|(_, s)| s.floored)
            .map(|(source, _)| source.clone())
            .collect(),
    }
}

/// TRAIN-only solver provenance and convergence diagnostics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FoundationRtHarmonizationDiagnostics {
    /// Solver version that produced the transforms.
    pub algorithm: FoundationRtHarmonizationAlgorithm,
    /// Reduced linear solver actually used (v1 only).
    #[serde(default)]
    pub schur_solver: Option<String>,
    /// LM model curvature used (v1 only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_curvature: Option<FoundationRtModelCurvature>,
    /// Why the solver stopped.
    pub stop_reason: FoundationRtHarmonizationStopReason,
    /// Latent TRAIN peptidoforms (shared by at least two fitted sources).
    pub latent_peptidoforms: usize,
    /// Source-peptidoform TRAIN observations entering the fit.
    pub shared_observations: usize,
    /// The `joint_pseudo_huber_fixed_scale_lm_v1` objective at the returned solution. For the
    /// legacy algorithm it is evaluated read-only at the legacy iterate for comparison.
    pub v1_objective: Option<f64>,
    /// RMS IRLS-scaled gradient at the solution (v1 only).
    pub final_scaled_gradient_rms: Option<f64>,
    /// Max-norm IRLS-scaled gradient at the solution (v1 only).
    pub final_scaled_gradient_max: Option<f64>,
    /// `(latent change, relative predicted decrease)` of the final Newton correction when the
    /// v1 fit stopped by the second-order test (see `joint_fit` docs); `None` otherwise.
    #[serde(default)]
    pub final_newton_check: Option<(f64, f64)>,
    /// Wall-clock solve time; informational, excluded from the calibration fingerprint.
    pub solve_seconds: f64,
    /// Fixed preliminary per-source residual scales used by v1 (empty for legacy).
    pub residual_scales: BTreeMap<String, f64>,
    /// Specification and support of the v1 preliminary scales (`None` for legacy).
    #[serde(default)]
    pub preliminary_scale: Option<FoundationRtPreliminaryScaleSummary>,
    /// Per-iteration trace.
    pub trace: Vec<FoundationRtHarmonizationIterationTrace>,
}

#[derive(Debug, Clone, Copy)]
struct AffineRawFromLatent {
    slope: f64,
    intercept: f64,
}

#[derive(Debug, Clone, Copy)]
struct InitialSourceScale {
    median: f64,
    robust_scale: f64,
}

/// Fit robust source-specific affine RT transforms strictly from TRAIN records.
pub fn fit_foundation_rt_harmonization(
    records: &[FoundationTrainingRecord],
    provenance: &[FoundationRecordProvenance],
    benchmark: &FoundationBenchmarkManifest,
    config: FoundationRtHarmonizationFitConfig,
) -> Result<FoundationRtHarmonizationFitResult> {
    config.validate()?;
    if records.len() != provenance.len() {
        anyhow::bail!("RT harmonization record/provenance lengths differ");
    }
    benchmark.validate_against_records(records)?;

    let train = aggregate_partition(records, provenance, benchmark, FoundationPartition::Train)?;
    let validation = aggregate_partition(
        records,
        provenance,
        benchmark,
        FoundationPartition::Validation,
    )?;
    let train_record_counts = train_record_counts(records, provenance, benchmark);
    fit_aggregated(
        &train,
        &validation,
        &train_record_counts,
        config,
        FingerprintScope::Benchmark(benchmark),
        false,
    )
}

/// One source-native RT label for observation-level fitting.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FoundationRtObservation {
    /// Benchmark partition of the record carrying this label.
    pub partition: FoundationPartition,
    /// Source identifier.
    pub source_id: String,
    /// Peptidoform key used to match observations across sources.
    pub peptidoform: String,
    /// Source-native RT label (`retention_time.normalized`).
    pub rt: f32,
}

/// Fit from record-level `(partition, source, peptidoform, rt)` labels.
///
/// Equivalent to [`fit_foundation_rt_harmonization`] on the same labels except that the
/// calibration fingerprint is derived from the aggregated labels instead of a benchmark
/// manifest. TEST observations and non-finite labels are ignored; only TRAIN labels fit transforms.
pub fn fit_foundation_rt_harmonization_from_observations(
    observations: &[FoundationRtObservation],
    config: FoundationRtHarmonizationFitConfig,
) -> Result<FoundationRtHarmonizationFitResult> {
    config.validate()?;
    let mut train_values = BTreeMap::<String, BTreeMap<String, Vec<f64>>>::new();
    let mut validation_values = BTreeMap::<String, BTreeMap<String, Vec<f64>>>::new();
    let mut train_record_counts = BTreeMap::<String, usize>::new();
    for observation in observations.iter().filter(|o| o.rt.is_finite()) {
        let target = match observation.partition {
            FoundationPartition::Train => {
                *train_record_counts
                    .entry(observation.source_id.clone())
                    .or_insert(0) += 1;
                &mut train_values
            }
            FoundationPartition::Validation => &mut validation_values,
            FoundationPartition::Test => continue,
        };
        target
            .entry(observation.source_id.clone())
            .or_default()
            .entry(observation.peptidoform.clone())
            .or_default()
            .push(f64::from(observation.rt));
    }
    let train = median_aggregate(train_values)?;
    let validation = median_aggregate(validation_values)?;
    let mut hash = StableFnv64::new();
    for (tag, data) in [("train", &train), ("validation", &validation)] {
        hash.str(tag);
        for (source, peptides) in data {
            hash.str(source);
            for (peptide, value) in peptides {
                hash.str(peptide);
                hash.u64(value.to_bits());
            }
        }
    }
    fit_aggregated(
        &train,
        &validation,
        &train_record_counts,
        config,
        FingerprintScope::Observations(hash.finish()),
        true,
    )
}

enum FingerprintScope<'a> {
    Benchmark(&'a FoundationBenchmarkManifest),
    Observations(u64),
}

struct SolverOutput {
    models: BTreeMap<String, AffineRawFromLatent>,
    iterations: usize,
    converged: bool,
    diagnostics: Option<FoundationRtHarmonizationDiagnostics>,
}

fn fit_aggregated(
    train: &AggregatedRt,
    validation: &AggregatedRt,
    train_record_counts: &BTreeMap<String, usize>,
    config: FoundationRtHarmonizationFitConfig,
    scope: FingerprintScope<'_>,
    legacy_diagnostics: bool,
) -> Result<FoundationRtHarmonizationFitResult> {
    let rt_labelled_sources: Vec<String> = train
        .iter()
        .filter(|(_, peptides)| !peptides.is_empty())
        .map(|(source, _)| source.clone())
        .collect();
    if rt_labelled_sources.len() < 2 {
        anyhow::bail!("RT harmonization requires at least two TRAIN sources with RT labels");
    }

    let overlap_counts = source_pair_overlap_counts(train);
    let fitted_sources = connected_rt_sources(
        &rt_labelled_sources,
        &overlap_counts,
        config.min_pair_overlap,
    )?;
    if fitted_sources.len() != rt_labelled_sources.len() {
        let fitted: BTreeSet<&String> = fitted_sources.iter().collect();
        let excluded: Vec<&String> = rt_labelled_sources
            .iter()
            .filter(|source| !fitted.contains(source))
            .collect();
        anyhow::bail!(
            "RT harmonization overlap graph is not connected at min_pair_overlap={}; disconnected RT sources: {:?}",
            config.min_pair_overlap,
            excluded
        );
    }

    let fitted_set: BTreeSet<String> = fitted_sources.iter().cloned().collect();
    let validation_rt_sources: Vec<String> = validation
        .iter()
        .filter(|(_, peptides)| !peptides.is_empty())
        .map(|(source, _)| source.clone())
        .collect();
    let missing_validation_sources: Vec<String> = validation_rt_sources
        .into_iter()
        .filter(|source| !fitted_set.contains(source))
        .collect();
    if !missing_validation_sources.is_empty() {
        anyhow::bail!(
            "RT harmonization validation contains sources without TRAIN-fit transforms: {:?}",
            missing_validation_sources
        );
    }
    let shared_peptides = shared_peptides_by_source(train, &fitted_set);
    for source in &fitted_sources {
        let shared = shared_peptides.get(source).map_or(0, BTreeSet::len);
        if shared < config.min_source_shared_peptides {
            anyhow::bail!(
                "RT source '{}' has only {} shared TRAIN peptidoforms; {} required",
                source,
                shared,
                config.min_source_shared_peptides
            );
        }
    }

    let initial_scales = initial_source_scales(train, &shared_peptides, &config)?;
    let mut latent = initialize_latent(train, &fitted_set, &initial_scales)?;
    gauge_fix_latent_only(&mut latent)?;

    let solver = match config.algorithm {
        FoundationRtHarmonizationAlgorithm::LegacyAlternatingMedianV0136 => {
            fit_legacy_alternating_median(
                train,
                &fitted_sources,
                &fitted_set,
                latent,
                &config,
                legacy_diagnostics,
            )?
        }
        FoundationRtHarmonizationAlgorithm::JointPseudoHuberFixedScaleLmV1 => {
            fit_joint_pseudo_huber_v1(train, &fitted_sources, &fitted_set, &config)?
        }
    };
    let SolverOutput {
        models: source_models,
        iterations: completed_iterations,
        converged,
        diagnostics,
    } = solver;
    if source_models.is_empty() {
        anyhow::bail!("RT harmonization did not produce source models");
    }

    let transform_bits: Vec<(String, u64, u64)> = fitted_sources
        .iter()
        .map(|source| {
            let model = source_models[source];
            let scale = config.canonical_scale / model.slope;
            let offset =
                config.canonical_center - config.canonical_scale * model.intercept / model.slope;
            (source.clone(), scale.to_bits(), offset.to_bits())
        })
        .collect();
    let calibration_id = calibration_fingerprint(&scope, &config, &transform_bits);

    let mut source_summaries = BTreeMap::new();
    let mut transforms = BTreeMap::new();
    for source in &fitted_sources {
        let model = source_models[source];
        let transform = FoundationRtHarmonizationTransform {
            scale: config.canonical_scale / model.slope,
            offset: config.canonical_center
                - config.canonical_scale * model.intercept / model.slope,
            calibration_id: calibration_id.clone(),
        };
        transform.validate()?;
        transforms.insert(source.clone(), transform.clone());
        let train_rt_records = train_record_counts.get(source).copied().unwrap_or(0);
        let train_rt_peptidoforms = train.get(source).map_or(0, BTreeMap::len);
        let shared_train_peptidoforms = shared_peptides.get(source).map_or(0, BTreeSet::len);
        let initial = initial_scales[source];
        source_summaries.insert(
            source.clone(),
            FoundationRtSourceCalibrationSummary {
                source_id: source.clone(),
                train_rt_records,
                train_rt_peptidoforms,
                shared_train_peptidoforms,
                source_native_median: initial.median,
                source_native_robust_scale: initial.robust_scale,
                transform,
            },
        );
    }

    let baseline_transforms: BTreeMap<String, FoundationRtHarmonizationTransform> = initial_scales
        .iter()
        .map(|(source, initial)| {
            (
                source.clone(),
                FoundationRtHarmonizationTransform {
                    scale: config.canonical_scale / initial.robust_scale,
                    offset: config.canonical_center
                        - config.canonical_scale * initial.median / initial.robust_scale,
                    calibration_id: "distribution-only-train-baseline".into(),
                },
            )
        })
        .collect();

    Ok(FoundationRtHarmonizationFitResult {
        calibration_id,
        config,
        iterations: completed_iterations,
        converged,
        rt_labelled_sources,
        fitted_sources,
        sources: source_summaries,
        train_distribution_baseline: cross_source_consistency(train, &baseline_transforms),
        train_harmonized: cross_source_consistency(train, &transforms),
        validation_distribution_baseline: cross_source_consistency(
            validation,
            &baseline_transforms,
        ),
        validation_harmonized: cross_source_consistency(validation, &transforms),
        diagnostics,
    })
}

/// Legacy v0136 alternating heuristic, unchanged arithmetic; also records its delta trace and the
/// v1 objective evaluated at its final iterate for comparison.
fn fit_legacy_alternating_median(
    train: &AggregatedRt,
    fitted_sources: &[String],
    fitted_set: &BTreeSet<String>,
    mut latent: BTreeMap<String, f64>,
    config: &FoundationRtHarmonizationFitConfig,
    with_diagnostics: bool,
) -> Result<SolverOutput> {
    let start = std::time::Instant::now();
    let mut source_models = BTreeMap::<String, AffineRawFromLatent>::new();
    let mut converged = false;
    let mut completed_iterations = 0usize;
    let mut trace = Vec::new();
    for iteration in 0..config.max_iterations {
        let mut next_models = BTreeMap::new();
        for source in fitted_sources {
            let peptides = train
                .get(source)
                .ok_or_else(|| anyhow!("missing source {source}"))?;
            let pairs: Vec<(f64, f64)> = peptides
                .iter()
                .filter_map(|(peptide, &raw)| latent.get(peptide).map(|&z| (z, raw)))
                .collect();
            if pairs.len() < config.min_source_shared_peptides {
                anyhow::bail!(
                    "RT source '{source}' lost required shared-peptide support during fit"
                );
            }
            let model = robust_linear_fit(&pairs, config.huber_delta, config.irls_iterations)?;
            if !(model.slope > 1.0e-10 && model.slope.is_finite() && model.intercept.is_finite()) {
                anyhow::bail!("RT source '{source}' produced invalid/non-positive affine slope");
            }
            next_models.insert(source.clone(), model);
        }

        let mut next_latent = BTreeMap::<String, f64>::new();
        let peptide_sources = invert_source_peptides(train, fitted_set);
        for (peptide, observations) in peptide_sources {
            if observations.len() < 2 {
                continue;
            }
            let mut estimates = Vec::with_capacity(observations.len());
            for (source, raw) in observations {
                if let Some(model) = next_models.get(&source) {
                    estimates.push((raw - model.intercept) / model.slope);
                }
            }
            if estimates.len() >= 2 {
                next_latent.insert(peptide, median(&mut estimates)?);
            }
        }
        if next_latent.is_empty() {
            anyhow::bail!("RT harmonization latent update produced no shared peptides");
        }
        gauge_fix_latent_and_models(&mut next_latent, &mut next_models)?;

        let delta = relative_latent_change(&latent, &next_latent);
        trace.push(FoundationRtHarmonizationIterationTrace {
            iteration: iteration + 1,
            relative_latent_change: delta,
            objective: None,
            relative_objective_decrease: None,
            scaled_gradient_rms: None,
            scaled_gradient_max: None,
            damping: None,
            rejected_steps: 0,
            linear_solver_iterations: None,
            elapsed_seconds: Some(start.elapsed().as_secs_f64()),
        });
        latent = next_latent;
        source_models = next_models;
        completed_iterations = iteration + 1;
        if delta <= config.convergence_tolerance {
            converged = true;
            break;
        }
    }
    let solve_seconds = start.elapsed().as_secs_f64();
    if !with_diagnostics {
        return Ok(SolverOutput {
            models: source_models,
            iterations: completed_iterations,
            converged,
            diagnostics: None,
        });
    }

    // Read-only comparison against the explicit v1 objective (same preliminary scales).
    let graph = joint_fit::ObservationGraph::build(train, fitted_sources)?;
    let (initial_latent, initial_models) =
        v1_initial_point(train, fitted_sources, fitted_set, config, &graph)?;
    let (sigma, _) = joint_fit::preliminary_scales(&graph, &initial_models)?;
    let legacy_models: Vec<AffineRawFromLatent> =
        fitted_sources.iter().map(|s| source_models[s]).collect();
    let legacy_latent: Vec<f64> = graph
        .peptides
        .iter()
        .map(|p| latent.get(p).copied().unwrap_or(f64::NAN))
        .collect();
    let objective = joint_fit::objective_at(
        &graph,
        &sigma,
        config.huber_delta,
        &legacy_models,
        &legacy_latent,
    );
    let stop_reason = if converged {
        FoundationRtHarmonizationStopReason::Converged
    } else {
        FoundationRtHarmonizationStopReason::MaxIterations
    };
    Ok(SolverOutput {
        models: source_models,
        iterations: completed_iterations,
        converged,
        diagnostics: Some(FoundationRtHarmonizationDiagnostics {
            algorithm: config.algorithm,
            schur_solver: None,
            model_curvature: None,
            stop_reason,
            latent_peptidoforms: graph.peptides.len(),
            shared_observations: graph.observations(),
            v1_objective: Some(objective),
            final_scaled_gradient_rms: None,
            final_scaled_gradient_max: None,
            final_newton_check: None,
            solve_seconds,
            residual_scales: BTreeMap::new(),
            preliminary_scale: None,
            trace,
        }),
    })
}

/// v1 starting point: the legacy distribution-standardized median latent and one legacy
/// per-source robust regression on it (deterministic, TRAIN-only).
fn v1_initial_point(
    train: &AggregatedRt,
    fitted_sources: &[String],
    fitted_set: &BTreeSet<String>,
    config: &FoundationRtHarmonizationFitConfig,
    graph: &joint_fit::ObservationGraph,
) -> Result<(Vec<f64>, Vec<AffineRawFromLatent>)> {
    let shared_peptides = shared_peptides_by_source(train, fitted_set);
    let initial_scales = initial_source_scales(train, &shared_peptides, config)?;
    let mut latent = initialize_latent(train, fitted_set, &initial_scales)?;
    gauge_fix_latent_only(&mut latent)?;
    let models = fitted_sources
        .iter()
        .map(|source| {
            let pairs: Vec<(f64, f64)> = train[source]
                .iter()
                .filter_map(|(peptide, &raw)| latent.get(peptide).map(|&z| (z, raw)))
                .collect();
            let model = robust_linear_fit(&pairs, config.huber_delta, config.irls_iterations)?;
            if !(model.slope > 1.0e-10 && model.slope.is_finite() && model.intercept.is_finite()) {
                anyhow::bail!("RT source '{source}' produced invalid/non-positive initial slope");
            }
            Ok(model)
        })
        .collect::<Result<Vec<_>>>()?;
    let latent_vec = graph
        .peptides
        .iter()
        .map(|p| {
            latent
                .get(p)
                .copied()
                .ok_or_else(|| anyhow!("RT harmonization latent missing peptidoform {p}"))
        })
        .collect::<Result<Vec<_>>>()?;
    Ok((latent_vec, models))
}

fn fit_joint_pseudo_huber_v1(
    train: &AggregatedRt,
    fitted_sources: &[String],
    fitted_set: &BTreeSet<String>,
    config: &FoundationRtHarmonizationFitConfig,
) -> Result<SolverOutput> {
    let start = std::time::Instant::now();
    let graph = joint_fit::ObservationGraph::build(train, fitted_sources)?;
    let (initial_latent, initial_models) =
        v1_initial_point(train, fitted_sources, fitted_set, config, &graph)?;
    let (sigma, support) = joint_fit::preliminary_scales(&graph, &initial_models)?;
    let preliminary_scale = preliminary_scale_summary(&graph.sources, &support);
    let schur = match config.schur_solver {
        FoundationRtSchurSolver::DenseCholesky => joint_fit::SchurSolve::DenseCholesky,
        FoundationRtSchurSolver::ConjugateGradient => joint_fit::SchurSolve::ConjugateGradient,
        FoundationRtSchurSolver::Auto
            if fitted_sources.len() <= joint_fit::AUTO_DENSE_MAX_SOURCES =>
        {
            joint_fit::SchurSolve::DenseCholesky
        }
        FoundationRtSchurSolver::Auto => joint_fit::SchurSolve::ConjugateGradient,
    };
    let output = joint_fit::fit_joint_pseudo_huber(joint_fit::JointFitInput {
        graph: &graph,
        initial_latent,
        initial_models,
        sigma,
        delta: config.huber_delta,
        max_iterations: config.max_iterations,
        tolerance: config.convergence_tolerance,
        schur,
        curvature: match config.model_curvature {
            FoundationRtModelCurvature::ExactNewton => joint_fit::ModelCurvature::ExactNewton,
            FoundationRtModelCurvature::IrlsGaussNewton => {
                joint_fit::ModelCurvature::IrlsGaussNewton
            }
        },
    })?;
    for (source, model) in &output.models {
        if !(model.slope > 0.0 && model.slope.is_finite() && model.intercept.is_finite()) {
            anyhow::bail!("RT source '{source}' produced invalid/non-positive affine slope");
        }
    }
    Ok(SolverOutput {
        models: output.models,
        iterations: output.iterations,
        converged: output.converged,
        diagnostics: Some(FoundationRtHarmonizationDiagnostics {
            algorithm: config.algorithm,
            schur_solver: Some(format!("{schur:?}")),
            model_curvature: Some(config.model_curvature),
            stop_reason: output.stop_reason,
            latent_peptidoforms: graph.peptides.len(),
            shared_observations: graph.observations(),
            v1_objective: Some(output.final_objective),
            final_scaled_gradient_rms: Some(output.final_scaled_gradient_rms),
            final_scaled_gradient_max: Some(output.final_scaled_gradient_max),
            final_newton_check: output.final_newton_check,
            solve_seconds: start.elapsed().as_secs_f64(),
            residual_scales: output.residual_scales,
            preliminary_scale: Some(preliminary_scale),
            trace: output.trace,
        }),
    })
}

/// Apply one already-fit transform to a training record while preserving source-native RT.
pub fn apply_foundation_rt_harmonization(
    record: &mut FoundationTrainingRecord,
    transform: &FoundationRtHarmonizationTransform,
) -> Result<()> {
    transform.validate()?;
    record.retention_time.harmonized = record
        .retention_time
        .normalized
        .and_then(|value| transform.harmonize(value));
    Ok(())
}

/// Cross-source RT consistency of one partition under caller-supplied transforms.
///
/// Identity transforms (`scale=1`, `offset=0`) measure the raw source-native coordinate.
/// This is read-only: it never fits or changes a record.
pub fn foundation_rt_partition_consistency(
    records: &[FoundationTrainingRecord],
    provenance: &[FoundationRecordProvenance],
    benchmark: &FoundationBenchmarkManifest,
    partition: FoundationPartition,
    transforms: &BTreeMap<String, FoundationRtHarmonizationTransform>,
) -> Result<FoundationRtCrossSourceConsistency> {
    let data = aggregate_partition(records, provenance, benchmark, partition)?;
    Ok(cross_source_consistency(&data, transforms))
}

type AggregatedRt = BTreeMap<String, BTreeMap<String, f64>>;

fn aggregate_partition(
    records: &[FoundationTrainingRecord],
    provenance: &[FoundationRecordProvenance],
    benchmark: &FoundationBenchmarkManifest,
    partition: FoundationPartition,
) -> Result<AggregatedRt> {
    let mut values = BTreeMap::<String, BTreeMap<String, Vec<f64>>>::new();
    for entry in benchmark
        .entries
        .iter()
        .filter(|entry| entry.partition == partition)
    {
        let record = records
            .get(entry.record_index)
            .ok_or_else(|| anyhow!("RT harmonization benchmark record out of bounds"))?;
        let Some(raw) = record
            .retention_time
            .normalized
            .filter(|value| value.is_finite())
        else {
            continue;
        };
        let source = provenance
            .get(entry.record_index)
            .ok_or_else(|| anyhow!("RT harmonization provenance record out of bounds"))?
            .source_id
            .clone();
        values
            .entry(source)
            .or_default()
            .entry(entry.peptidoform.clone())
            .or_default()
            .push(f64::from(raw));
    }

    median_aggregate(values)
}

fn median_aggregate(values: BTreeMap<String, BTreeMap<String, Vec<f64>>>) -> Result<AggregatedRt> {
    let mut aggregated = BTreeMap::new();
    for (source, peptides) in values {
        let mut out = BTreeMap::new();
        for (peptide, mut observations) in peptides {
            out.insert(peptide, median(&mut observations)?);
        }
        aggregated.insert(source, out);
    }
    Ok(aggregated)
}

fn source_pair_overlap_counts(data: &AggregatedRt) -> BTreeMap<(String, String), usize> {
    let mut peptide_sources = BTreeMap::<String, Vec<String>>::new();
    for (source, peptides) in data {
        for peptide in peptides.keys() {
            peptide_sources
                .entry(peptide.clone())
                .or_default()
                .push(source.clone());
        }
    }
    let mut counts = BTreeMap::new();
    for mut sources in peptide_sources.into_values() {
        sources.sort();
        sources.dedup();
        for left in 0..sources.len() {
            for right in (left + 1)..sources.len() {
                *counts
                    .entry((sources[left].clone(), sources[right].clone()))
                    .or_insert(0) += 1;
            }
        }
    }
    counts
}

fn connected_rt_sources(
    sources: &[String],
    overlaps: &BTreeMap<(String, String), usize>,
    min_overlap: usize,
) -> Result<Vec<String>> {
    let source_set: BTreeSet<String> = sources.iter().cloned().collect();
    let mut adjacency = BTreeMap::<String, BTreeSet<String>>::new();
    for source in sources {
        adjacency.entry(source.clone()).or_default();
    }
    for ((left, right), &count) in overlaps {
        if count >= min_overlap && source_set.contains(left) && source_set.contains(right) {
            adjacency
                .entry(left.clone())
                .or_default()
                .insert(right.clone());
            adjacency
                .entry(right.clone())
                .or_default()
                .insert(left.clone());
        }
    }

    let mut seen = BTreeSet::new();
    let mut components = Vec::<Vec<String>>::new();
    for source in sources {
        if seen.contains(source) {
            continue;
        }
        let mut queue = VecDeque::from([source.clone()]);
        let mut component = Vec::new();
        seen.insert(source.clone());
        while let Some(current) = queue.pop_front() {
            component.push(current.clone());
            if let Some(neighbors) = adjacency.get(&current) {
                for neighbor in neighbors {
                    if seen.insert(neighbor.clone()) {
                        queue.push_back(neighbor.clone());
                    }
                }
            }
        }
        component.sort();
        components.push(component);
    }
    components.sort_by(|left, right| right.len().cmp(&left.len()).then_with(|| left.cmp(right)));
    components
        .into_iter()
        .next()
        .ok_or_else(|| anyhow!("RT harmonization found no source-overlap component"))
}

fn shared_peptides_by_source(
    data: &AggregatedRt,
    fitted_sources: &BTreeSet<String>,
) -> BTreeMap<String, BTreeSet<String>> {
    let mut peptide_count = BTreeMap::<String, usize>::new();
    for (source, peptides) in data {
        if !fitted_sources.contains(source) {
            continue;
        }
        for peptide in peptides.keys() {
            *peptide_count.entry(peptide.clone()).or_insert(0) += 1;
        }
    }
    let mut output = BTreeMap::<String, BTreeSet<String>>::new();
    for (source, peptides) in data {
        if !fitted_sources.contains(source) {
            continue;
        }
        for peptide in peptides.keys() {
            if peptide_count.get(peptide).copied().unwrap_or_default() >= 2 {
                output
                    .entry(source.clone())
                    .or_default()
                    .insert(peptide.clone());
            }
        }
    }
    output
}

fn initial_source_scales(
    data: &AggregatedRt,
    shared: &BTreeMap<String, BTreeSet<String>>,
    config: &FoundationRtHarmonizationFitConfig,
) -> Result<BTreeMap<String, InitialSourceScale>> {
    let mut output = BTreeMap::new();
    for (source, peptides) in shared {
        let source_values = data
            .get(source)
            .ok_or_else(|| anyhow!("missing RT source {source}"))?;
        let mut values: Vec<f64> = peptides
            .iter()
            .filter_map(|peptide| source_values.get(peptide).copied())
            .collect();
        if values.len() < config.min_source_shared_peptides {
            anyhow::bail!("RT source '{source}' has insufficient shared values for initialization");
        }
        let med = median(&mut values)?;
        let scale = robust_scale(&values, med)?;
        output.insert(
            source.clone(),
            InitialSourceScale {
                median: med,
                robust_scale: scale,
            },
        );
    }
    Ok(output)
}

fn initialize_latent(
    data: &AggregatedRt,
    fitted_sources: &BTreeSet<String>,
    initial: &BTreeMap<String, InitialSourceScale>,
) -> Result<BTreeMap<String, f64>> {
    let peptide_sources = invert_source_peptides(data, fitted_sources);
    let mut latent = BTreeMap::new();
    for (peptide, observations) in peptide_sources {
        if observations.len() < 2 {
            continue;
        }
        let mut standardized = Vec::with_capacity(observations.len());
        for (source, raw) in observations {
            let init = initial
                .get(&source)
                .ok_or_else(|| anyhow!("missing RT source initialization for {source}"))?;
            standardized.push((raw - init.median) / init.robust_scale);
        }
        latent.insert(peptide, median(&mut standardized)?);
    }
    Ok(latent)
}

fn invert_source_peptides(
    data: &AggregatedRt,
    fitted_sources: &BTreeSet<String>,
) -> BTreeMap<String, Vec<(String, f64)>> {
    let mut output = BTreeMap::<String, Vec<(String, f64)>>::new();
    for (source, peptides) in data {
        if !fitted_sources.contains(source) {
            continue;
        }
        for (peptide, &raw) in peptides {
            output
                .entry(peptide.clone())
                .or_default()
                .push((source.clone(), raw));
        }
    }
    output
}

fn robust_linear_fit(
    pairs: &[(f64, f64)],
    huber_delta: f64,
    iterations: usize,
) -> Result<AffineRawFromLatent> {
    if pairs.len() < 2 {
        anyhow::bail!("robust affine RT fit requires at least two observations");
    }
    let mut weights = vec![1.0f64; pairs.len()];
    let mut model = weighted_linear_fit(pairs, &weights)?;
    for _ in 0..iterations {
        let mut abs_residuals: Vec<f64> = pairs
            .iter()
            .map(|&(x, y)| (y - (model.slope * x + model.intercept)).abs())
            .collect();
        let med_abs = median(&mut abs_residuals)?;
        let sigma = (1.4826 * med_abs).max(1.0e-8);
        let threshold = huber_delta * sigma;
        for (weight, &(x, y)) in weights.iter_mut().zip(pairs) {
            let residual = (y - (model.slope * x + model.intercept)).abs();
            *weight = if residual <= threshold || residual == 0.0 {
                1.0
            } else {
                threshold / residual
            };
        }
        model = weighted_linear_fit(pairs, &weights)?;
    }
    Ok(model)
}

fn weighted_linear_fit(pairs: &[(f64, f64)], weights: &[f64]) -> Result<AffineRawFromLatent> {
    if pairs.len() != weights.len() || pairs.is_empty() {
        anyhow::bail!("weighted affine RT fit received inconsistent arrays");
    }
    let weight_sum: f64 = weights.iter().sum();
    if !(weight_sum > 0.0 && weight_sum.is_finite()) {
        anyhow::bail!("weighted affine RT fit has invalid total weight");
    }
    let x_mean = pairs
        .iter()
        .zip(weights)
        .map(|(&(x, _), &w)| w * x)
        .sum::<f64>()
        / weight_sum;
    let y_mean = pairs
        .iter()
        .zip(weights)
        .map(|(&(_, y), &w)| w * y)
        .sum::<f64>()
        / weight_sum;
    let covariance = pairs
        .iter()
        .zip(weights)
        .map(|(&(x, y), &w)| w * (x - x_mean) * (y - y_mean))
        .sum::<f64>();
    let variance = pairs
        .iter()
        .zip(weights)
        .map(|(&(x, _), &w)| w * (x - x_mean).powi(2))
        .sum::<f64>();
    if !(variance > 1.0e-12 && variance.is_finite()) {
        anyhow::bail!("weighted affine RT fit has degenerate latent variance");
    }
    let slope = covariance / variance;
    let intercept = y_mean - slope * x_mean;
    Ok(AffineRawFromLatent { slope, intercept })
}

fn gauge_fix_latent_only(latent: &mut BTreeMap<String, f64>) -> Result<()> {
    let mut values: Vec<f64> = latent.values().copied().collect();
    let med = median(&mut values)?;
    let scale = robust_scale(&values, med)?;
    for value in latent.values_mut() {
        *value = (*value - med) / scale;
    }
    Ok(())
}

fn gauge_fix_latent_and_models(
    latent: &mut BTreeMap<String, f64>,
    models: &mut BTreeMap<String, AffineRawFromLatent>,
) -> Result<()> {
    let mut values: Vec<f64> = latent.values().copied().collect();
    let med = median(&mut values)?;
    let scale = robust_scale(&values, med)?;
    for value in latent.values_mut() {
        *value = (*value - med) / scale;
    }
    for model in models.values_mut() {
        let old_slope = model.slope;
        model.slope = old_slope * scale;
        model.intercept += old_slope * med;
    }
    Ok(())
}

fn relative_latent_change(old: &BTreeMap<String, f64>, new: &BTreeMap<String, f64>) -> f64 {
    let mut numerator = 0.0f64;
    let mut denominator = 0.0f64;
    let mut count = 0usize;
    for (peptide, &value) in new {
        if let Some(&previous) = old.get(peptide) {
            numerator += (value - previous).powi(2);
            denominator += previous.powi(2);
            count += 1;
        }
    }
    if count == 0 {
        return f64::INFINITY;
    }
    (numerator / count as f64).sqrt() / ((denominator / count as f64).sqrt().max(1.0))
}

fn cross_source_consistency(
    data: &AggregatedRt,
    transforms: &BTreeMap<String, FoundationRtHarmonizationTransform>,
) -> FoundationRtCrossSourceConsistency {
    let fitted_set: BTreeSet<String> = transforms.keys().cloned().collect();
    let peptide_sources = invert_source_peptides(data, &fitted_set);
    let mut squared = 0.0f64;
    let mut absolute = 0.0f64;
    let mut observations = 0usize;
    let mut shared = 0usize;
    for (_peptide, raw_observations) in peptide_sources {
        let mut values: Vec<f64> = raw_observations
            .iter()
            .filter_map(|(source, raw)| {
                transforms
                    .get(source)
                    .map(|transform| transform.scale * raw + transform.offset)
            })
            .filter(|value| value.is_finite())
            .collect();
        if values.len() < 2 {
            continue;
        }
        let consensus = match median(&mut values) {
            Ok(value) => value,
            Err(_) => continue,
        };
        shared += 1;
        for value in values {
            let error = value - consensus;
            absolute += error.abs();
            squared += error * error;
            observations += 1;
        }
    }
    FoundationRtCrossSourceConsistency {
        shared_peptidoforms: shared,
        observations,
        mean_absolute_deviation: (observations > 0).then_some(absolute / observations as f64),
        root_mean_squared_deviation: (observations > 0)
            .then_some((squared / observations as f64).sqrt()),
    }
}

fn train_record_counts(
    records: &[FoundationTrainingRecord],
    provenance: &[FoundationRecordProvenance],
    benchmark: &FoundationBenchmarkManifest,
) -> BTreeMap<String, usize> {
    let mut counts = BTreeMap::new();
    for entry in benchmark
        .entries
        .iter()
        .filter(|entry| entry.partition == FoundationPartition::Train)
    {
        let finite = records
            .get(entry.record_index)
            .and_then(|record| record.retention_time.normalized)
            .is_some_and(f32::is_finite);
        if let (true, Some(item)) = (finite, provenance.get(entry.record_index)) {
            *counts.entry(item.source_id.clone()).or_insert(0) += 1;
        }
    }
    counts
}

fn robust_scale(values: &[f64], center: f64) -> Result<f64> {
    if values.len() < 2 {
        anyhow::bail!("robust RT scale requires at least two values");
    }
    let mut deviations: Vec<f64> = values.iter().map(|value| (value - center).abs()).collect();
    let mad = median(&mut deviations)?;
    let mad_scale = 1.4826 * mad;
    if mad_scale > 1.0e-8 && mad_scale.is_finite() {
        return Ok(mad_scale);
    }
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    let variance = values
        .iter()
        .map(|value| (value - mean).powi(2))
        .sum::<f64>()
        / values.len() as f64;
    let sd = variance.sqrt();
    if sd > 1.0e-8 && sd.is_finite() {
        Ok(sd)
    } else {
        anyhow::bail!("RT values have degenerate robust scale")
    }
}

fn median(values: &mut [f64]) -> Result<f64> {
    if values.is_empty() {
        anyhow::bail!("median requires at least one value");
    }
    values.sort_by(f64::total_cmp);
    let middle = values.len() / 2;
    Ok(if values.len() % 2 == 0 {
        0.5 * (values[middle - 1] + values[middle])
    } else {
        values[middle]
    })
}

fn calibration_fingerprint(
    scope: &FingerprintScope<'_>,
    config: &FoundationRtHarmonizationFitConfig,
    transforms: &[(String, u64, u64)],
) -> String {
    let mut hash = StableFnv64::new();
    // The legacy algorithm keeps its v0136 fingerprint byte-for-byte; other versions are tagged.
    match config.algorithm {
        FoundationRtHarmonizationAlgorithm::LegacyAlternatingMedianV0136 => {
            hash.str("foundation-rt-harmonization-v0136");
        }
        algorithm => {
            hash.str("foundation-rt-harmonization-versioned");
            hash.str(algorithm.as_str());
            hash.str(config.schur_solver.as_str());
            hash.str(joint_fit::PRELIMINARY_SCALE_METHOD);
            // Hashed only when non-default so existing exact-Newton calibration ids are unchanged.
            if !config.model_curvature.is_exact_newton() {
                hash.str("model_curvature");
                hash.str(config.model_curvature.as_str());
            }
        }
    }
    match scope {
        FingerprintScope::Benchmark(benchmark) => {
            hash.u64(benchmark.dataset_fingerprint);
            hash.u64(benchmark.manifest_fingerprint());
        }
        FingerprintScope::Observations(observations) => {
            hash.str("observations");
            hash.u64(*observations);
        }
    }
    hash.usize(config.min_pair_overlap);
    hash.usize(config.min_source_shared_peptides);
    hash.usize(config.max_iterations);
    hash.u64(config.convergence_tolerance.to_bits());
    hash.u64(config.huber_delta.to_bits());
    hash.usize(config.irls_iterations);
    hash.u64(config.canonical_center.to_bits());
    hash.u64(config.canonical_scale.to_bits());
    for (source, scale, offset) in transforms {
        hash.str(source);
        hash.u64(*scale);
        hash.u64(*offset);
    }
    format!("fnv1a64:{:016x}", hash.finish())
}

struct StableFnv64(u64);

impl StableFnv64 {
    fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }

    fn bytes(&mut self, bytes: &[u8]) {
        for byte in bytes {
            self.0 ^= u64::from(*byte);
            self.0 = self.0.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }

    fn u64(&mut self, value: u64) {
        self.bytes(&value.to_le_bytes());
    }

    fn usize(&mut self, value: usize) {
        self.u64(value as u64);
    }

    fn str(&mut self, value: &str) {
        self.usize(value.len());
        self.bytes(value.as_bytes());
    }

    fn finish(self) -> u64 {
        self.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn affine_transform_round_trips() {
        let transform = FoundationRtHarmonizationTransform {
            scale: 0.5,
            offset: 10.0,
            calibration_id: "test".into(),
        };
        let harmonized = transform.harmonize(80.0).unwrap();
        assert!((harmonized - 50.0).abs() < 1.0e-6);
        let source = transform.source_native(harmonized).unwrap();
        assert!((source - 80.0).abs() < 1.0e-6);
    }

    #[test]
    fn consistency_separates_native_and_harmonized_coordinates() {
        // Source b reports 2 * a - 60 for each shared peptide; c is unfitted.
        let mut data = AggregatedRt::new();
        for (peptide, latent) in [("AAK", 20.0f64), ("CCK", 40.0), ("DDK", 60.0)] {
            data.entry("a".into())
                .or_default()
                .insert(peptide.into(), latent);
            data.entry("b".into())
                .or_default()
                .insert(peptide.into(), 2.0 * latent - 60.0);
            data.entry("c".into())
                .or_default()
                .insert(peptide.into(), 999.0);
        }
        let transform = |scale: f64, offset: f64| FoundationRtHarmonizationTransform {
            scale,
            offset,
            calibration_id: "test".into(),
        };
        let native = BTreeMap::from([
            ("a".to_string(), transform(1.0, 0.0)),
            ("b".to_string(), transform(1.0, 0.0)),
        ]);
        let harmonized = BTreeMap::from([
            ("a".to_string(), transform(1.0, 0.0)),
            ("b".to_string(), transform(0.5, 30.0)),
        ]);
        let native = cross_source_consistency(&data, &native);
        let harmonized = cross_source_consistency(&data, &harmonized);
        assert_eq!(native.shared_peptidoforms, 3);
        assert_eq!(native.observations, 6);
        // Native |a-b| = 40, 20, 0; each observation is |a-b|/2 from the median -> MAD 10.
        assert!((native.mean_absolute_deviation.unwrap() - 10.0).abs() < 1.0e-9);
        assert!(harmonized.mean_absolute_deviation.unwrap() < 1.0e-9);
        assert_eq!(
            cross_source_consistency(&data, &BTreeMap::new()).observations,
            0
        );
    }

    #[test]
    fn robust_affine_fit_recovers_positive_scale_with_outlier() {
        let mut pairs: Vec<(f64, f64)> = (0..100)
            .map(|index| {
                let x = (index as f64 - 50.0) / 10.0;
                (x, 2.5 * x + 17.0)
            })
            .collect();
        pairs.push((0.0, 500.0));
        let fit = robust_linear_fit(&pairs, 1.5, 12).unwrap();
        assert!((fit.slope - 2.5).abs() < 0.05, "slope={}", fit.slope);
        assert!(
            (fit.intercept - 17.0).abs() < 0.1,
            "intercept={}",
            fit.intercept
        );
    }
}
