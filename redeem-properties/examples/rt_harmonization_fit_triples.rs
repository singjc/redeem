//! Fit TRAIN-only RT harmonization from a `partition\tsource_id\tpeptidoform\trt` TSV on stdin.
//!
//! ```text
//! zcat fit_triples.tsv.gz | rt_harmonization_fit_triples \
//!     --algorithm legacy_alternating_median_v0136|joint_pseudo_huber_fixed_scale_lm_v1 \
//!     [--schur-solver auto|dense_cholesky|conjugate_gradient] \
//!     [--model-curvature exact_newton|irls_gauss_newton] --max-iterations 50 --out fit.yaml
//! ```
//!
//! Writes the full fit result (transforms, consistency metrics, solver diagnostics and trace) as
//! YAML. Only TRAIN rows fit transforms; VALIDATION rows are used for read-only consistency.

use anyhow::{bail, Context, Result};
use redeem_properties::foundation::{
    fit_foundation_rt_harmonization_from_observations, FoundationPartition,
    FoundationRtHarmonizationAlgorithm, FoundationRtHarmonizationFitConfig,
    FoundationRtModelCurvature, FoundationRtObservation, FoundationRtSchurSolver,
};
use std::io::BufRead;

fn main() -> Result<()> {
    let mut config = FoundationRtHarmonizationFitConfig::default();
    let mut out = None;
    let mut args = std::env::args().skip(1);
    while let Some(flag) = args.next() {
        let value = args
            .next()
            .with_context(|| format!("missing value for {flag}"))?;
        match flag.as_str() {
            "--algorithm" => {
                config.algorithm =
                    serde_yaml::from_str::<FoundationRtHarmonizationAlgorithm>(&value)
                        .with_context(|| format!("unknown algorithm {value}"))?
            }
            "--max-iterations" => config.max_iterations = value.parse()?,
            "--huber-delta" => config.huber_delta = value.parse()?,
            "--schur-solver" => {
                config.schur_solver = serde_yaml::from_str::<FoundationRtSchurSolver>(&value)
                    .with_context(|| format!("unknown schur solver {value}"))?
            }
            "--model-curvature" => {
                config.model_curvature = serde_yaml::from_str::<FoundationRtModelCurvature>(&value)
                    .with_context(|| format!("unknown model curvature {value}"))?
            }
            "--out" => out = Some(value),
            _ => bail!("unknown flag {flag}"),
        }
    }
    let out = out.context("--out is required")?;

    let started = std::time::Instant::now();
    let stdin = std::io::stdin();
    let mut observations = Vec::new();
    for (index, line) in stdin.lock().lines().enumerate() {
        let line = line?;
        if index == 0 {
            if line != "partition\tsource_id\tpeptidoform\trt" {
                bail!("unexpected header {line:?}");
            }
            continue;
        }
        let mut fields = line.split('\t');
        let (Some(partition), Some(source), Some(peptide), Some(rt), None) = (
            fields.next(),
            fields.next(),
            fields.next(),
            fields.next(),
            fields.next(),
        ) else {
            bail!("malformed line {}", index + 1);
        };
        let partition = match partition.to_ascii_lowercase().as_str() {
            "train" => FoundationPartition::Train,
            "validation" => FoundationPartition::Validation,
            "test" => FoundationPartition::Test,
            other => bail!("unknown partition {other:?} on line {}", index + 1),
        };
        observations.push(FoundationRtObservation {
            partition,
            source_id: source.to_string(),
            peptidoform: peptide.to_string(),
            rt: rt.parse()?,
        });
    }
    let read_seconds = started.elapsed().as_secs_f64();
    // Schur-complement assembly work: sum over shared TRAIN peptidoforms of (sources)^2.
    let mut sources_per_peptide =
        std::collections::BTreeMap::<&str, std::collections::BTreeSet<&str>>::new();
    for observation in observations
        .iter()
        .filter(|o| o.partition == FoundationPartition::Train && o.rt.is_finite())
    {
        sources_per_peptide
            .entry(observation.peptidoform.as_str())
            .or_default()
            .insert(observation.source_id.as_str());
    }
    let (mut shared, mut work, mut max_k) = (0usize, 0u128, 0usize);
    for sources in sources_per_peptide.values().filter(|s| s.len() >= 2) {
        shared += 1;
        work += (sources.len() * sources.len()) as u128;
        max_k = max_k.max(sources.len());
    }
    eprintln!(
        "shared_train_peptidoforms={shared} schur_pairs={work} max_sources_per_peptide={max_k}"
    );
    drop(sources_per_peptide);
    eprintln!(
        "read {} observations in {read_seconds:.1}s; fitting {} max_iterations={}",
        observations.len(),
        config.algorithm.as_str(),
        config.max_iterations
    );
    let fit_started = std::time::Instant::now();
    let result = fit_foundation_rt_harmonization_from_observations(&observations, config)?;
    let fit_seconds = fit_started.elapsed().as_secs_f64();
    let diagnostics = result.diagnostics.as_ref().context("missing diagnostics")?;
    eprintln!(
        "algorithm={} schur={:?} converged={} iterations={} stop={:?} sources={} latent={} obs={} v1_objective={:?} grad_rms={:?} grad_max={:?} solve_s={:.1} fit_s={fit_seconds:.1} calibration={}",
        diagnostics.algorithm.as_str(),
        format!("{:?}/{:?}", diagnostics.schur_solver, diagnostics.model_curvature),
        result.converged,
        result.iterations,
        diagnostics.stop_reason,
        result.fitted_sources.len(),
        diagnostics.latent_peptidoforms,
        diagnostics.shared_observations,
        diagnostics.v1_objective,
        diagnostics.final_scaled_gradient_rms,
        diagnostics.final_scaled_gradient_max,
        diagnostics.solve_seconds,
        result.calibration_id
    );
    eprintln!("preliminary_scale: {:?}", diagnostics.preliminary_scale);
    for (label, value) in [
        ("train_baseline", &result.train_distribution_baseline),
        ("train_harmonized", &result.train_harmonized),
        (
            "validation_baseline",
            &result.validation_distribution_baseline,
        ),
        ("validation_harmonized", &result.validation_harmonized),
    ] {
        eprintln!(
            "{label}: shared={} obs={} mad={:?} rmsd={:?}",
            value.shared_peptidoforms,
            value.observations,
            value.mean_absolute_deviation,
            value.root_mean_squared_deviation
        );
    }
    for item in &diagnostics.trace {
        eprintln!(
            "trace it={} dlat={:.6e} obj={:?} dobj={:?} grad_rms={:?} grad_max={:?} damping={:?} rejected={} linear={:?} t={:?}",
            item.iteration,
            item.relative_latent_change,
            item.objective,
            item.relative_objective_decrease,
            item.scaled_gradient_rms,
            item.scaled_gradient_max,
            item.damping,
            item.rejected_steps,
            item.linear_solver_iterations,
            item.elapsed_seconds
        );
    }
    std::fs::write(&out, serde_yaml::to_string(&result)?)?;
    Ok(())
}
