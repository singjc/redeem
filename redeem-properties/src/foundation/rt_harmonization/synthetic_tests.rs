//! Adversarial synthetic source-graph tests for RT harmonization convergence.

use super::*;

/// Deterministic SplitMix64 (Steele, Lea & Flood 2014) so fixtures need no RNG dependency.
pub(super) struct SplitMix64(u64);

impl SplitMix64 {
    pub(super) fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub(super) fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    pub(super) fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    pub(super) fn normal(&mut self) -> f64 {
        // Box-Muller.
        let u1 = self.uniform().max(1.0e-300);
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }
}

#[derive(Clone)]
pub(super) struct SyntheticSpec {
    pub seed: u64,
    pub clusters: usize,
    pub sources_per_cluster: usize,
    pub peptides_per_cluster: usize,
    pub common_peptides: usize,
    /// Peptides each regular source observes.
    pub peptides_per_source: usize,
    /// Fraction of a source's peptides drawn from the common pool.
    pub common_fraction: f64,
    /// Latent-unit noise range per source.
    pub noise: (f64, f64),
    /// Gross-outlier probability.
    pub outlier_rate: f64,
    /// Max source-specific smooth nonlinearity amplitude (latent units).
    pub nonlinearity: f64,
    /// Sources that see only `weak_support` peptides.
    pub weak_sources: usize,
    pub weak_support: usize,
    /// Bridge peptides come from the next cluster's pool (a chain graph, like fractionated runs)
    /// instead of a global common pool.
    pub chain: bool,
}

impl Default for SyntheticSpec {
    fn default() -> Self {
        Self {
            seed: 20261204,
            clusters: 6,
            sources_per_cluster: 10,
            peptides_per_cluster: 1500,
            common_peptides: 400,
            peptides_per_source: 500,
            common_fraction: 0.15,
            noise: (0.02, 0.25),
            outlier_rate: 0.04,
            nonlinearity: 0.15,
            weak_sources: 3,
            weak_support: 40,
            chain: false,
        }
    }
}

pub(super) struct SyntheticTruth {
    /// source -> (a, b) with raw = a * latent + b on the nonlinearity-free part.
    pub affine: BTreeMap<String, (f64, f64)>,
}

/// Generate TRAIN/VALIDATION labels on a clustered, weakly bridged source graph with
/// heteroscedastic noise, gross outliers and mild per-source nonlinearity (affine misspecification).
pub(super) fn synthetic_observations(
    spec: &SyntheticSpec,
) -> (Vec<FoundationRtObservation>, SyntheticTruth) {
    let mut rng = SplitMix64::new(spec.seed);
    let total_peptides = spec.common_peptides + spec.clusters * spec.peptides_per_cluster;
    // Skewed latent RT distribution (real gradients are not uniform).
    let latent: Vec<f64> = (0..total_peptides)
        .map(|_| {
            let u = rng.uniform();
            4.0 * u.powf(1.4) - 2.0
        })
        .collect();
    // ~20% of peptidoforms are held out as VALIDATION in every source that sees them.
    let validation: Vec<bool> = (0..total_peptides).map(|_| rng.uniform() < 0.2).collect();
    let mut observations = Vec::new();
    let mut affine = BTreeMap::new();
    let mut emit = |rng: &mut SplitMix64, source: &str, peptides: &[usize], scale: f64| {
        let a = 0.3 + 2.7 * rng.uniform();
        let b = -50.0 + 100.0 * rng.uniform();
        let noise = spec.noise.0 + (spec.noise.1 - spec.noise.0) * rng.uniform();
        let bend = spec.nonlinearity * (2.0 * rng.uniform() - 1.0);
        let phase = rng.uniform() * std::f64::consts::TAU;
        affine.insert(source.to_string(), (a * scale, b));
        for &p in peptides {
            let z = latent[p];
            let mut value = z + bend * (1.3 * z + phase).sin() + noise * rng.normal();
            if rng.uniform() < spec.outlier_rate {
                value = -2.5 + 5.0 * rng.uniform();
            }
            observations.push(FoundationRtObservation {
                partition: if validation[p] {
                    FoundationPartition::Validation
                } else {
                    FoundationPartition::Train
                },
                source_id: source.to_string(),
                peptidoform: format!("PEP{p:06}"),
                rt: (a * scale * value + b) as f32,
            });
        }
    };
    let sample = |rng: &mut SplitMix64, base: usize, len: usize, count: usize| {
        let mut chosen = BTreeSet::new();
        while chosen.len() < count.min(len) {
            // Power-law popularity inside the pool.
            let u = rng.uniform();
            chosen.insert(base + ((u * u * len as f64) as usize).min(len - 1));
        }
        chosen.into_iter().collect::<Vec<_>>()
    };
    for cluster in 0..spec.clusters {
        let base = spec.common_peptides + cluster * spec.peptides_per_cluster;
        for member in 0..spec.sources_per_cluster {
            let common = (spec.peptides_per_source as f64 * spec.common_fraction) as usize;
            let mut peptides = if spec.chain {
                let next = (cluster + 1) % spec.clusters;
                if cluster + 1 == spec.clusters {
                    Vec::new()
                } else {
                    let next_base = spec.common_peptides + next * spec.peptides_per_cluster;
                    sample(&mut rng, next_base, spec.peptides_per_cluster, common)
                }
            } else {
                sample(&mut rng, 0, spec.common_peptides, common)
            };
            peptides.extend(sample(
                &mut rng,
                base,
                spec.peptides_per_cluster,
                spec.peptides_per_source - common,
            ));
            let scale = if member % 3 == 0 { 60.0 } else { 1.0 };
            emit(
                &mut rng,
                &format!("c{cluster}_s{member:02}"),
                &peptides,
                scale,
            );
        }
    }
    for weak in 0..spec.weak_sources {
        let cluster = weak % spec.clusters;
        let base = spec.common_peptides + cluster * spec.peptides_per_cluster;
        let peptides = sample(
            &mut rng,
            base,
            spec.peptides_per_cluster / 4,
            spec.weak_support,
        );
        emit(&mut rng, &format!("weak_{weak}"), &peptides, 1.0);
    }
    (observations, SyntheticTruth { affine })
}

fn config(
    algorithm: FoundationRtHarmonizationAlgorithm,
    iterations: usize,
) -> FoundationRtHarmonizationFitConfig {
    FoundationRtHarmonizationFitConfig {
        max_iterations: iterations,
        algorithm,
        ..Default::default()
    }
}

fn print_trace(label: &str, result: &FoundationRtHarmonizationFitResult) {
    let diagnostics = result.diagnostics.as_ref().unwrap();
    eprintln!(
        "{label}: converged={} iterations={} stop={:?} latent={} obs={} v1_objective={:?} grad_rms={:?} secs={:.3} train_mad={:?} val_mad={:?}",
        result.converged,
        result.iterations,
        diagnostics.stop_reason,
        diagnostics.latent_peptidoforms,
        diagnostics.shared_observations,
        diagnostics.v1_objective,
        diagnostics.final_scaled_gradient_rms,
        diagnostics.solve_seconds,
        result.train_harmonized.mean_absolute_deviation,
        result.validation_harmonized.mean_absolute_deviation,
    );
    let n = diagnostics.trace.len();
    for item in &diagnostics.trace {
        if item.iteration <= 5 || item.iteration % 25 == 0 || item.iteration + 3 > n {
            eprintln!(
                "  it {:4} dlat {:.3e} obj {:?} dobj {:?} grad {:?} damp {:?} rej {}",
                item.iteration,
                item.relative_latent_change,
                item.objective,
                item.relative_objective_decrease,
                item.scaled_gradient_rms,
                item.damping,
                item.rejected_steps
            );
        }
    }
}

/// Diagnostic reproduction: `cargo test --release ... synthetic_trace -- --ignored --nocapture`.
#[test]
#[ignore]
fn synthetic_trace() {
    let spec = SyntheticSpec::default();
    let (observations, _) = synthetic_observations(&spec);
    let legacy = fit_foundation_rt_harmonization_from_observations(
        &observations,
        config(
            FoundationRtHarmonizationAlgorithm::LegacyAlternatingMedianV0136,
            300,
        ),
    )
    .unwrap();
    print_trace("legacy", &legacy);
    let v1 = fit_foundation_rt_harmonization_from_observations(
        &observations,
        config(
            FoundationRtHarmonizationAlgorithm::JointPseudoHuberFixedScaleLmV1,
            300,
        ),
    )
    .unwrap();
    print_trace("v1", &v1);
}

/// Chain of 12 clusters bridged only to their neighbour (fractionation-like source graph).
pub(super) fn chain_spec() -> SyntheticSpec {
    SyntheticSpec {
        clusters: 12,
        sources_per_cluster: 8,
        peptides_per_cluster: 900,
        peptides_per_source: 300,
        common_fraction: 0.08,
        chain: true,
        ..SyntheticSpec::default()
    }
}

/// Diagnostic variants isolating the slow mode.
#[test]
#[ignore]
fn synthetic_variants() {
    let base = SyntheticSpec::default();
    let variants: Vec<(&str, SyntheticSpec, f64)> = vec![
        ("base", base.clone(), 1.5),
        ("chain12", chain_spec(), 1.5),
        ("ls_delta1e6", base.clone(), 1.0e6),
        (
            "no_outliers",
            SyntheticSpec {
                outlier_rate: 0.0,
                ..base.clone()
            },
            1.5,
        ),
        (
            "no_bend",
            SyntheticSpec {
                nonlinearity: 0.0,
                ..base.clone()
            },
            1.5,
        ),
        (
            "clean",
            SyntheticSpec {
                nonlinearity: 0.0,
                outlier_rate: 0.0,
                ..base.clone()
            },
            1.5,
        ),
        (
            "clean_ls",
            SyntheticSpec {
                nonlinearity: 0.0,
                outlier_rate: 0.0,
                ..base.clone()
            },
            1.0e6,
        ),
    ];
    for (label, spec, delta) in variants {
        let (observations, _) = synthetic_observations(&spec);
        for algorithm in [
            FoundationRtHarmonizationAlgorithm::LegacyAlternatingMedianV0136,
            FoundationRtHarmonizationAlgorithm::JointPseudoHuberFixedScaleLmV1,
        ] {
            let mut cfg = config(algorithm, 200);
            cfg.huber_delta = delta;
            let result =
                fit_foundation_rt_harmonization_from_observations(&observations, cfg).unwrap();
            let d = result.diagnostics.as_ref().unwrap();
            let last = d.trace.last().unwrap();
            let at = |k: usize| d.trace.get(k - 1).map(|t| t.relative_latent_change);
            eprintln!(
                "{label:12} {:32} conv={} it={} obj={:?} dlat@10={:?} @50={:?} @100={:?} last={:.2e} grad={:?}",
                algorithm.as_str(), result.converged, result.iterations, d.v1_objective,
                at(10), at(50), at(100), last.relative_latent_change, d.final_scaled_gradient_rms
            );
        }
    }
}

/// Long legacy run on the chain graph: does the heuristic eventually converge, and where to?
#[test]
#[ignore]
fn synthetic_chain_long_legacy() {
    let (observations, _) = synthetic_observations(&chain_spec());
    let v1 = fit_foundation_rt_harmonization_from_observations(
        &observations,
        config(
            FoundationRtHarmonizationAlgorithm::JointPseudoHuberFixedScaleLmV1,
            200,
        ),
    )
    .unwrap();
    for (label, delta) in [("huber", 1.5), ("ls", 1.0e6)] {
        let mut cfg = config(
            FoundationRtHarmonizationAlgorithm::LegacyAlternatingMedianV0136,
            4000,
        );
        cfg.huber_delta = delta;
        let legacy = fit_foundation_rt_harmonization_from_observations(&observations, cfg).unwrap();
        let d = legacy.diagnostics.as_ref().unwrap();
        let milestones: Vec<String> = d
            .trace
            .iter()
            .filter(|t| [1, 10, 50, 100, 200, 500, 1000, 2000, 3000, 4000].contains(&t.iteration))
            .map(|t| format!("{}:{:.2e}", t.iteration, t.relative_latent_change))
            .collect();
        // Max |harmonized difference| between legacy and v1 at each source's median RT.
        let mut max_diff = 0.0f64;
        for (source, summary) in &legacy.sources {
            let other = &v1.sources[source].transform;
            let x = summary.source_native_median;
            let diff = (summary.transform.scale * x + summary.transform.offset
                - (other.scale * x + other.offset))
                .abs();
            max_diff = max_diff.max(diff);
        }
        eprintln!(
            "legacy[{label}] converged={} it={} trace={milestones:?} train_mad={:?} val_mad={:?} max|legacy-v1|@median={max_diff:.3}",
            legacy.converged, legacy.iterations,
            legacy.train_harmonized.mean_absolute_deviation,
            legacy.validation_harmonized.mean_absolute_deviation,
        );
    }
    eprintln!(
        "v1 converged={} it={} train_mad={:?} val_mad={:?}",
        v1.converged,
        v1.iterations,
        v1.train_harmonized.mean_absolute_deviation,
        v1.validation_harmonized.mean_absolute_deviation
    );
}

// ---------------------------------------------------------------------------------------------
// Regression tests (run by default).
// ---------------------------------------------------------------------------------------------

const V1: FoundationRtHarmonizationAlgorithm =
    FoundationRtHarmonizationAlgorithm::JointPseudoHuberFixedScaleLmV1;
const LEGACY: FoundationRtHarmonizationAlgorithm =
    FoundationRtHarmonizationAlgorithm::LegacyAlternatingMedianV0136;

/// Small fractionation-like chain graph, cheap enough for debug-mode tests.
fn small_chain_spec() -> SyntheticSpec {
    SyntheticSpec {
        clusters: 10,
        sources_per_cluster: 4,
        peptides_per_cluster: 400,
        peptides_per_source: 160,
        common_fraction: 0.25,
        weak_sources: 0,
        chain: true,
        ..SyntheticSpec::default()
    }
}

fn small_spec() -> SyntheticSpec {
    SyntheticSpec {
        clusters: 3,
        sources_per_cluster: 5,
        peptides_per_cluster: 500,
        common_peptides: 100,
        peptides_per_source: 180,
        common_fraction: 0.35,
        weak_sources: 2,
        ..SyntheticSpec::default()
    }
}

fn fit(
    observations: &[FoundationRtObservation],
    algorithm: FoundationRtHarmonizationAlgorithm,
    iterations: usize,
) -> FoundationRtHarmonizationFitResult {
    fit_foundation_rt_harmonization_from_observations(observations, config(algorithm, iterations))
        .unwrap()
}

fn transform_bits(result: &FoundationRtHarmonizationFitResult) -> Vec<(String, u64, u64)> {
    result
        .sources
        .iter()
        .map(|(source, summary)| {
            (
                source.clone(),
                summary.transform.scale.to_bits(),
                summary.transform.offset.to_bits(),
            )
        })
        .collect()
}

#[test]
fn legacy_alternation_is_slow_on_chain_graph_where_v1_converges() {
    let (observations, _) = synthetic_observations(&small_chain_spec());
    let legacy = fit(&observations, LEGACY, 100);
    let legacy_trace = &legacy.diagnostics.as_ref().unwrap().trace;
    assert!(
        !legacy.converged,
        "legacy unexpectedly converged in {}",
        legacy.iterations
    );
    assert_eq!(legacy.iterations, 100);
    let last = legacy_trace.last().unwrap().relative_latent_change;
    assert!(last > 1.0e-5, "legacy delta at 100 = {last:e}");

    let v1 = fit(&observations, V1, 100);
    assert!(v1.converged);
    assert!(v1.iterations < 60, "v1 iterations {}", v1.iterations);
    assert_eq!(v1.config.convergence_tolerance, 1.0e-6);
    // Same TRAIN data, same objective yardstick: v1 is at least as good as legacy-at-cap.
    let v1_objective = v1.diagnostics.as_ref().unwrap().v1_objective.unwrap();
    let legacy_objective = legacy.diagnostics.as_ref().unwrap().v1_objective.unwrap();
    assert!(
        v1_objective <= legacy_objective,
        "{v1_objective} > {legacy_objective}"
    );
}

#[test]
fn v1_converges_under_unchanged_tolerance_with_monotone_objective() {
    let (observations, _) = synthetic_observations(&small_spec());
    let result = fit(&observations, V1, 200);
    let diagnostics = result.diagnostics.as_ref().unwrap();
    let tol = FoundationRtHarmonizationFitConfig::default().convergence_tolerance;
    assert_eq!(tol, 1.0e-6);
    assert_eq!(result.config.convergence_tolerance, tol);
    assert!(result.converged);
    assert_eq!(
        diagnostics.stop_reason,
        FoundationRtHarmonizationStopReason::Converged
    );
    assert!(result.iterations < 200);
    let mut previous = f64::INFINITY;
    for item in &diagnostics.trace {
        let objective = item.objective.unwrap();
        assert!(
            objective.is_finite() && objective < previous,
            "non-monotone at {}",
            item.iteration
        );
        previous = objective;
    }
    assert_eq!(diagnostics.v1_objective, Some(previous));
    // Documented stop rule: gradient test AND either the last accepted step or the declined
    // final Newton correction is below tol in both latent change and relative objective change.
    assert!(diagnostics.final_scaled_gradient_rms.unwrap() <= tol);
    let (step_change, objective_change) = match diagnostics.final_newton_check {
        Some(check) => check,
        None => {
            let last = diagnostics.trace.last().unwrap();
            (
                last.relative_latent_change,
                last.relative_objective_decrease.unwrap(),
            )
        }
    };
    assert!(step_change <= tol, "{step_change:e}");
    assert!(
        (0.0..=tol).contains(&objective_change),
        "{objective_change:e}"
    );
    for summary in result.sources.values() {
        summary.transform.validate().unwrap();
        assert!(summary.transform.scale > 0.0);
    }
    for scale in diagnostics.residual_scales.values() {
        assert!(*scale > 0.0 && scale.is_finite());
    }
    assert_eq!(
        diagnostics.residual_scales.len(),
        result.fitted_sources.len()
    );
    let baseline = result
        .train_distribution_baseline
        .mean_absolute_deviation
        .unwrap();
    let harmonized = result.train_harmonized.mean_absolute_deviation.unwrap();
    assert!(harmonized < baseline, "{harmonized} >= {baseline}");
    let baseline = result
        .validation_distribution_baseline
        .mean_absolute_deviation
        .unwrap();
    let harmonized = result
        .validation_harmonized
        .mean_absolute_deviation
        .unwrap();
    assert!(
        harmonized < baseline,
        "validation {harmonized} >= {baseline}"
    );
}

#[test]
fn v1_recovers_true_affine_maps_up_to_the_latent_gauge() {
    let spec = SyntheticSpec {
        noise: (0.001, 0.002),
        outlier_rate: 0.0,
        nonlinearity: 0.0,
        ..small_spec()
    };
    let (observations, truth) = synthetic_observations(&spec);
    let result = fit(&observations, V1, 200);
    assert!(result.converged);
    // harmonized = scale_s * (A_s v + B_s) + offset_s must equal alpha v + beta for every source:
    // scale_s * A_s is common and offset_s + scale_s * B_s is common.
    let products: Vec<(f64, f64)> = result
        .sources
        .iter()
        .map(|(source, summary)| {
            let (a, b) = truth.affine[source];
            let t = &summary.transform;
            (t.scale * a, t.offset + t.scale * b)
        })
        .collect();
    let (alpha, beta) = products[0];
    for (product, intercept) in &products {
        assert!(
            ((product - alpha) / alpha).abs() < 2.0e-3,
            "{product} vs {alpha}"
        );
        assert!((intercept - beta).abs() < 0.1, "{intercept} vs {beta}");
    }
}

#[test]
fn v1_is_equivariant_to_source_native_affine_relabeling() {
    let (observations, _) = synthetic_observations(&small_spec());
    let reference = fit(&observations, V1, 200);
    let target = "c1_s02";
    let relabeled: Vec<FoundationRtObservation> = observations
        .iter()
        .cloned()
        .map(|mut o| {
            if o.source_id == target {
                // Exactly representable relabeling: raw' = 4 raw + 8.
                o.rt = o.rt * 4.0 + 8.0;
            }
            o
        })
        .collect();
    let result = fit(&relabeled, V1, 200);
    for item in [&reference, &result] {
        let d = item.diagnostics.as_ref().unwrap();
        eprintln!(
            "stop={:?} it={} grad={:?}",
            d.stop_reason, item.iterations, d.final_scaled_gradient_rms
        );
        for t in d.trace.iter().rev().take(4) {
            eprintln!("  {t:?}");
        }
    }
    assert!(reference.converged && result.converged);
    for (source, summary) in &result.sources {
        let expected = &reference.sources[source].transform;
        let (scale, offset) = if source == target {
            (
                expected.scale / 4.0,
                expected.offset - 8.0 * expected.scale / 4.0,
            )
        } else {
            (expected.scale, expected.offset)
        };
        let got = &summary.transform;
        assert!(
            ((got.scale - scale) / scale).abs() < 1.0e-5,
            "{source}: {} vs {scale}",
            got.scale
        );
        assert!(
            (got.offset - offset).abs() < 1.0e-3,
            "{source}: {} vs {offset}",
            got.offset
        );
    }
}

#[test]
fn validation_and_test_labels_never_change_fitted_transforms() {
    for algorithm in [LEGACY, V1] {
        let (observations, _) = synthetic_observations(&small_spec());
        let reference = fit(&observations, algorithm, 60);
        let mut rng = SplitMix64::new(99);
        let mut perturbed: Vec<FoundationRtObservation> = observations
            .iter()
            .cloned()
            .map(|mut o| {
                if o.partition == FoundationPartition::Validation {
                    o.rt = (-5.0 * f64::from(o.rt) + 1000.0 * rng.uniform()) as f32;
                }
                o
            })
            .collect();
        let test_rows: Vec<FoundationRtObservation> = observations
            .iter()
            .take(500)
            .cloned()
            .map(|mut o| {
                o.partition = FoundationPartition::Test;
                o.rt = 1.0e4 * rng.uniform() as f32;
                o
            })
            .collect();
        perturbed.extend(test_rows.iter().cloned());
        let result = fit(&perturbed, algorithm, 60);
        assert_eq!(
            transform_bits(&reference),
            transform_bits(&result),
            "{algorithm:?}"
        );
        assert_eq!(reference.train_harmonized, result.train_harmonized);
        assert_ne!(
            reference.validation_harmonized,
            result.validation_harmonized
        );
        // TEST rows alone change nothing at all, including the calibration fingerprint.
        let mut with_test = observations.clone();
        with_test.extend(test_rows);
        assert_eq!(
            fit(&with_test, algorithm, 60).calibration_id,
            reference.calibration_id
        );
    }
}

#[test]
fn v1_is_bitwise_deterministic_across_runs_and_thread_counts() {
    let (observations, _) = synthetic_observations(&small_spec());
    let run = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| fit(&observations, V1, 200))
    };
    let one = run(1);
    let four = run(4);
    let again = run(4);
    assert_eq!(transform_bits(&one), transform_bits(&four));
    assert_eq!(one.calibration_id, four.calibration_id);
    assert_eq!(four.calibration_id, again.calibration_id);
    assert!(one.calibration_id.starts_with("fnv1a64:"));
    let legacy = fit(&observations, LEGACY, 200);
    assert_ne!(legacy.calibration_id, one.calibration_id);
}

#[test]
fn disconnected_or_weakly_supported_sources_fail_closed() {
    let spec = SyntheticSpec {
        common_fraction: 0.0,
        weak_sources: 0,
        ..small_spec()
    };
    let (observations, _) = synthetic_observations(&spec);
    for algorithm in [LEGACY, V1] {
        let error =
            fit_foundation_rt_harmonization_from_observations(&observations, config(algorithm, 50))
                .unwrap_err()
                .to_string();
        assert!(error.contains("not connected"), "{error}");
    }
    let spec = SyntheticSpec {
        weak_support: 12,
        ..small_spec()
    };
    let (observations, _) = synthetic_observations(&spec);
    for algorithm in [LEGACY, V1] {
        let error =
            fit_foundation_rt_harmonization_from_observations(&observations, config(algorithm, 50))
                .unwrap_err()
                .to_string();
        assert!(
            error.contains("shared TRAIN peptidoforms") || error.contains("not connected"),
            "{error}"
        );
    }
}

#[test]
fn matrix_free_pcg_reduced_solve_matches_dense_solution() {
    for spec in [small_spec(), small_chain_spec()] {
        let (observations, _) = synthetic_observations(&spec);
        let dense = fit_foundation_rt_harmonization_from_observations(
            &observations,
            FoundationRtHarmonizationFitConfig {
                schur_solver: FoundationRtSchurSolver::DenseCholesky,
                ..config(V1, 200)
            },
        )
        .unwrap();
        let pcg = fit_foundation_rt_harmonization_from_observations(
            &observations,
            FoundationRtHarmonizationFitConfig {
                schur_solver: FoundationRtSchurSolver::ConjugateGradient,
                ..config(V1, 200)
            },
        )
        .unwrap();
        assert!(dense.converged && pcg.converged);
        assert_ne!(
            dense.calibration_id, pcg.calibration_id,
            "solver must be fingerprinted"
        );
        let pcg_diagnostics = pcg.diagnostics.as_ref().unwrap();
        assert_eq!(
            pcg_diagnostics.schur_solver.as_deref(),
            Some("ConjugateGradient")
        );
        let dense_objective = dense.diagnostics.as_ref().unwrap().v1_objective.unwrap();
        let pcg_objective = pcg_diagnostics.v1_objective.unwrap();
        assert!(((dense_objective - pcg_objective) / dense_objective).abs() < 1.0e-9);
        for (source, summary) in &pcg.sources {
            let reference = &dense.sources[source].transform;
            let x = summary.source_native_median;
            let difference = (summary.transform.scale * x + summary.transform.offset)
                - (reference.scale * x + reference.offset);
            assert!(difference.abs() < 1.0e-4, "{source}: {difference}");
        }
    }
}

#[test]
fn v1_exhausting_max_iterations_is_reported_as_not_converged() {
    let (observations, _) = synthetic_observations(&small_spec());
    let result = fit(&observations, V1, 2);
    assert!(!result.converged);
    assert_eq!(result.iterations, 2);
    assert_eq!(
        result.diagnostics.as_ref().unwrap().stop_reason,
        FoundationRtHarmonizationStopReason::MaxIterations
    );
    for summary in result.sources.values() {
        summary.transform.validate().unwrap();
    }
}

fn records_fixture(
    observations: &[FoundationRtObservation],
) -> (
    Vec<FoundationTrainingRecord>,
    Vec<FoundationRecordProvenance>,
    FoundationBenchmarkManifest,
) {
    use super::super::data::RetentionTimeLabels;
    use super::super::featurize::PeptidoformInput;
    const RESIDUES: &[u8] = b"ACDEFGHILM";
    let mut records = Vec::new();
    let mut provenance = Vec::new();
    for (index, observation) in observations.iter().enumerate() {
        let digits: String = observation
            .peptidoform
            .trim_start_matches("PEP")
            .bytes()
            .map(|d| RESIDUES[(d - b'0') as usize] as char)
            .collect();
        let mut record = FoundationTrainingRecord {
            peptidoform: PeptidoformInput::unmodified(format!("G{digits}K")),
            retention_time: RetentionTimeLabels::default(),
            ccs: None,
            fragments: Vec::new(),
            observed_spectrum_peaks: Vec::new(),
            context: Default::default(),
            run_id: None,
        };
        record.retention_time.normalized = Some(observation.rt);
        records.push(record);
        provenance.push(FoundationRecordProvenance {
            source_index: 0,
            source_id: observation.source_id.clone(),
            source_record_index: index,
        });
    }
    let manifest = super::super::build_foundation_benchmark_manifest(
        &records,
        super::super::FoundationSplitConfig::default(),
        false,
    )
    .unwrap();
    (records, provenance, manifest)
}

/// Golden values were produced by the unmodified develop code (fcd9a6d) on this fixture; the
/// legacy default must reproduce them bit-for-bit and keep its serialized form unchanged.
#[test]
fn legacy_default_records_path_is_bitwise_unchanged() {
    let spec = SyntheticSpec {
        weak_sources: 0,
        ..small_spec()
    };
    let (observations, _) = synthetic_observations(&spec);
    let (records, provenance, manifest) = records_fixture(&observations);
    let result = fit_foundation_rt_harmonization(
        &records,
        &provenance,
        &manifest,
        FoundationRtHarmonizationFitConfig::default(),
    )
    .unwrap();
    assert!(result.diagnostics.is_none());
    let yaml = serde_yaml::to_string(&result).unwrap();
    assert!(
        !yaml.contains("algorithm"),
        "legacy output gained an algorithm key"
    );
    assert!(!yaml.contains("diagnostics"));
    eprintln!(
        "legacy golden: calibration={} iterations={} converged={}",
        result.calibration_id, result.iterations, result.converged
    );
    assert_eq!(result.calibration_id, LEGACY_GOLDEN_CALIBRATION_ID);
    assert_eq!(result.iterations, LEGACY_GOLDEN_ITERATIONS);
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in yaml.bytes() {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    assert_eq!(
        (hash, yaml.len()),
        LEGACY_GOLDEN_YAML_FNV_AND_LEN,
        "serialized legacy fit changed"
    );
    // An explicit v1 config is versioned in both the config and fingerprint.
    let v1 =
        fit_foundation_rt_harmonization(&records, &provenance, &manifest, config(V1, 200)).unwrap();
    assert!(v1.converged);
    assert_ne!(v1.calibration_id, result.calibration_id);
    assert!(serde_yaml::to_string(&v1.config)
        .unwrap()
        .contains("joint_pseudo_huber_fixed_scale_lm_v1"));
    let round_trip: FoundationRtHarmonizationFitConfig =
        serde_yaml::from_str(&serde_yaml::to_string(&result.config).unwrap()).unwrap();
    assert_eq!(round_trip, FoundationRtHarmonizationFitConfig::default());
}

const LEGACY_GOLDEN_CALIBRATION_ID: &str = "fnv1a64:6b38b9678bc198e4";
const LEGACY_GOLDEN_ITERATIONS: usize = 37;
const LEGACY_GOLDEN_YAML_FNV_AND_LEN: (u64, usize) = (0x9095_a313_3335_6734, 6454);

/// Exact-Newton v1 calibration ids and iteration counts recorded at 0c21047 (before the
/// `model_curvature` option existed) for `small_spec` and `small_chain_spec`.
const V1_EXACT_PINNED_0C21047: [(&str, usize, u64); 2] = [
    ("fnv1a64:0d4335da40180a85", 10, 0x408d_6e15_757b_0ea4),
    ("fnv1a64:2c88bdd5138d6df3", 13, 0x4095_06f3_2564_a1b9),
];

fn irls_config(iterations: usize) -> FoundationRtHarmonizationFitConfig {
    FoundationRtHarmonizationFitConfig {
        model_curvature: FoundationRtModelCurvature::IrlsGaussNewton,
        ..config(V1, iterations)
    }
}

#[test]
fn model_curvature_is_opt_in_frozen_and_fingerprinted() {
    // Default config does not serialize the field: legacy and exact-v1 configs are unchanged.
    let default_yaml =
        serde_yaml::to_string(&FoundationRtHarmonizationFitConfig::default()).unwrap();
    assert!(!default_yaml.contains("model_curvature"));
    assert!(!serde_yaml::to_string(&config(V1, 50))
        .unwrap()
        .contains("model_curvature"));
    let irls_yaml = serde_yaml::to_string(&irls_config(50)).unwrap();
    assert!(
        irls_yaml.contains("model_curvature: irls_gauss_newton"),
        "{irls_yaml}"
    );
    let parsed: FoundationRtHarmonizationFitConfig = serde_yaml::from_str(&irls_yaml).unwrap();
    assert_eq!(parsed, irls_config(50));
    // Old configs without the field parse to the default.
    let parsed_default: FoundationRtHarmonizationFitConfig =
        serde_yaml::from_str(&default_yaml).unwrap();
    assert_eq!(
        parsed_default.model_curvature,
        FoundationRtModelCurvature::ExactNewton
    );
    // Not applicable to the legacy algorithm.
    let legacy_irls = FoundationRtHarmonizationFitConfig {
        model_curvature: FoundationRtModelCurvature::IrlsGaussNewton,
        ..config(LEGACY, 50)
    };
    assert!(legacy_irls.validate().is_err());

    for (spec, (pinned_id, pinned_iterations, pinned_objective)) in
        [small_spec(), small_chain_spec()]
            .iter()
            .zip(V1_EXACT_PINNED_0C21047)
    {
        let (observations, _) = synthetic_observations(spec);
        let exact = fit(&observations, V1, 200);
        let exact_diagnostics = exact.diagnostics.as_ref().unwrap();
        // Existing exact-Newton variant is unchanged.
        assert_eq!(exact.calibration_id, pinned_id);
        assert_eq!(exact.iterations, pinned_iterations);
        assert_eq!(
            exact_diagnostics.v1_objective.unwrap().to_bits(),
            pinned_objective
        );
        assert_eq!(
            exact_diagnostics.model_curvature,
            Some(FoundationRtModelCurvature::ExactNewton)
        );
        let irls =
            fit_foundation_rt_harmonization_from_observations(&observations, irls_config(200))
                .unwrap();
        let irls_diagnostics = irls.diagnostics.as_ref().unwrap();
        assert_ne!(
            irls.calibration_id, exact.calibration_id,
            "curvature must be fingerprinted"
        );
        assert_eq!(
            irls.config.model_curvature,
            FoundationRtModelCurvature::IrlsGaussNewton
        );
        assert_eq!(
            irls_diagnostics.model_curvature,
            Some(FoundationRtModelCurvature::IrlsGaussNewton)
        );
        // Same fixed objective inputs: identical preliminary scales.
        assert_eq!(
            irls_diagnostics.residual_scales,
            exact_diagnostics.residual_scales
        );
        assert_eq!(
            irls_diagnostics.preliminary_scale,
            exact_diagnostics.preliminary_scale
        );
    }
}

#[test]
fn irls_model_curvature_converges_monotonically_to_the_same_optimum() {
    let tol = 1.0e-6;
    for spec in [small_spec(), small_chain_spec()] {
        let (observations, _) = synthetic_observations(&spec);
        let exact = fit(&observations, V1, 200);
        for schur in [
            FoundationRtSchurSolver::DenseCholesky,
            FoundationRtSchurSolver::ConjugateGradient,
        ] {
            let irls = fit_foundation_rt_harmonization_from_observations(
                &observations,
                FoundationRtHarmonizationFitConfig {
                    schur_solver: schur,
                    ..irls_config(200)
                },
            )
            .unwrap();
            let diagnostics = irls.diagnostics.as_ref().unwrap();
            eprintln!(
                "irls {schur:?}: converged={} iterations={} (exact {}) objective={:.12e} (exact {:.12e})",
                irls.converged,
                irls.iterations,
                exact.iterations,
                diagnostics.v1_objective.unwrap(),
                exact.diagnostics.as_ref().unwrap().v1_objective.unwrap()
            );
            assert!(irls.converged);
            assert_eq!(irls.config.convergence_tolerance, tol);
            assert_eq!(
                diagnostics.stop_reason,
                FoundationRtHarmonizationStopReason::Converged
            );
            assert!(diagnostics.final_scaled_gradient_rms.unwrap() <= tol);
            let mut previous = f64::INFINITY;
            for item in &diagnostics.trace {
                let objective = item.objective.unwrap();
                assert!(objective < previous, "non-monotone at {}", item.iteration);
                previous = objective;
            }
            let exact_objective = exact.diagnostics.as_ref().unwrap().v1_objective.unwrap();
            assert!(
                ((previous - exact_objective) / exact_objective).abs() < 1.0e-9,
                "{previous} vs {exact_objective}"
            );
            for (source, summary) in &irls.sources {
                let reference = &exact.sources[source].transform;
                let x = summary.source_native_median;
                let difference = (summary.transform.scale * x + summary.transform.offset)
                    - (reference.scale * x + reference.offset);
                assert!(difference.abs() < 1.0e-4, "{source}: {difference}");
            }
        }
    }
}
