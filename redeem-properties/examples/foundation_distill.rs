//! Distil a foundation teacher into a small fast student checkpoint.
//!
//! foundation_distill --rt-ms2-checkpoint V052 --ccs-checkpoint V035 \
//!     --peptides peptides.yaml --output STUDENT_DIR [--config distill.yaml] [--size small|tiny]
//!
//! `peptides.yaml` uses the batch-prediction request schema (rows of sequence,
//! modifications, charge, precursor_mz, nce, instrument); peaks/rt are ignored. The
//! teacher is the original v0.52 research stack. The student is a standard
//! FoundationModel checkpoint for `foundation_batch_predict --rt-ms2-checkpoint`.
use anyhow::{bail, ensure, Context, Result};
use candle_core::Device;
use redeem_properties::foundation::batch_prediction::BatchPredictionRequest;
use redeem_properties::foundation::distill::{
    distill_foundation_student, small_student_config, FoundationDistillConfig,
};
use redeem_properties::foundation::ResearchV0520Mobility;
use std::{collections::HashMap, path::Path, time::Instant};

fn main() -> Result<()> {
    env_logger::init();
    let mut args = std::env::args().skip(1);
    let mut options = HashMap::new();
    while let Some(key) = args.next() {
        ensure!(
            [
                "--rt-ms2-checkpoint",
                "--ccs-checkpoint",
                "--peptides",
                "--output",
                "--config",
                "--size"
            ]
            .contains(&key.as_str()),
            "unknown option {key}"
        );
        options.insert(key, args.next().context("option requires a value")?);
    }
    let get = |k: &str| options.get(k).with_context(|| format!("missing {k}"));
    let request: BatchPredictionRequest =
        serde_yaml::from_str(&std::fs::read_to_string(get("--peptides")?)?)?;
    let inputs = request.prediction_inputs()?;
    let config: FoundationDistillConfig = match options.get("--config") {
        Some(p) => serde_yaml::from_str(&std::fs::read_to_string(p)?)?,
        None => FoundationDistillConfig::default(),
    };
    let mut student = small_student_config();
    match options.get("--size").map(String::as_str).unwrap_or("small") {
        "small" => {}
        "tiny" => {
            student.peptide.model_dim = 64;
            student.peptide.transformer_ff_dim = 128;
            student.peptide.transformer_layers = 2;
            student.peptide.graph_hidden_dim = 32;
        }
        other => bail!("unknown --size {other} (small|tiny)"),
    }
    let t = Instant::now();
    let teacher = ResearchV0520Mobility::load(
        Path::new(get("--rt-ms2-checkpoint")?),
        Path::new(get("--ccs-checkpoint")?),
        Device::Cpu,
    )?;
    let output = Path::new(get("--output")?);
    let summary =
        distill_foundation_student(&teacher, &inputs, student, &config, output, Device::Cpu)?;
    std::fs::write(
        output.join("distill_summary.yaml"),
        serde_yaml::to_string(&summary)?,
    )?;
    eprintln!(
        "distilled {} train / {} validation peptides in {:.0}s; validation: {:?}",
        summary.train_records,
        summary.validation_records,
        t.elapsed().as_secs_f64(),
        summary.validation
    );
    Ok(())
}
