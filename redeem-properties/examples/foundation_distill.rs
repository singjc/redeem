//! Distil a foundation teacher into a small fast student checkpoint.
//!
//! foundation_distill --peptides peptides.yaml --output STUDENT_DIR
//!     (--teacher-checkpoint TEACHER_DIR | --labels teacher_response.yaml)
//!     [--config distill.yaml] [--size tiny|small|medium] [--train-threads N]
//!
//! `peptides.yaml` uses the batch-prediction request schema (rows of sequence,
//! modifications, charge, precursor_mz, nce, instrument); peaks/rt are ignored. With
//! `--teacher-checkpoint` a unified FoundationModel teacher labels the peptides live. With
//! `--labels`, a cached `foundation_batch_predict` response for the same request is used
//! instead, so training can be re-run without the slow teacher. `--train-threads` caps
//! training parallelism: the student's small matrices do not scale past a few threads.
//! The student is a standard FoundationModel checkpoint for
//! `foundation_batch_predict --checkpoint STUDENT_DIR`.
use anyhow::{bail, ensure, Context, Result};
use candle_core::Device;
use redeem_properties::foundation::batch_prediction::{
    input_fingerprint, BatchPredictionRequest, BatchPredictionResponse,
};
use redeem_properties::foundation::distill::{
    distill_from_records, labelled_record, small_student_config, teacher_labelled_records,
    FoundationDistillConfig,
};
use redeem_properties::foundation::FoundationModel;
use redeem_properties::models::model_interface::PredictionOutput;
use std::{collections::HashMap, path::Path, time::Instant};

fn main() -> Result<()> {
    env_logger::init();
    ensure!(
        std::env::var_os("SLURM_JOB_ID").is_some(),
        "BLOCKED: foundation_distill must run on Codon through Slurm; submit the job with sbatch instead of running this executable locally"
    );
    let mut args = std::env::args().skip(1);
    let mut options = HashMap::new();
    while let Some(key) = args.next() {
        ensure!(
            [
                "--teacher-checkpoint",
                "--labels",
                "--peptides",
                "--output",
                "--config",
                "--size",
                "--train-threads"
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
        "medium" => {
            student.peptide.model_dim = 256;
            student.peptide.num_attention_heads = 8;
            student.peptide.transformer_ff_dim = 512;
            student.peptide.transformer_layers = 4;
            student.peptide.graph_hidden_dim = 128;
        }
        other => bail!("unknown --size {other} (tiny|small|medium)"),
    }
    let t = Instant::now();
    let records = match options.get("--labels") {
        Some(path) => {
            let response: BatchPredictionResponse =
                serde_yaml::from_str(&std::fs::read_to_string(path)?)
                    .with_context(|| format!("parse teacher labels {path}"))?;
            let by_id: HashMap<_, _> = response
                .rows
                .into_iter()
                .map(|r| (r.id.clone(), r))
                .collect();
            ensure!(
                by_id.len() == request.rows.len(),
                "labels must cover every peptide row"
            );
            request
                .rows
                .iter()
                .zip(&inputs)
                .map(|(row, input)| {
                    let label = by_id
                        .get(&row.id)
                        .with_context(|| format!("no teacher label for row {}", row.id))?;
                    ensure!(
                        label.input_fingerprint.as_deref() == Some(&input_fingerprint(input)),
                        "teacher label for row {} was predicted from different model inputs \
                         (or has no input_fingerprint); regenerate {path} with foundation_batch_predict",
                        row.id
                    );
                    let output = PredictionOutput {
                        rt: label.predicted_rt,
                        ccs: label.predicted_ccs,
                        ms2: label.predicted_ms2.clone(),
                    };
                    labelled_record(input, output)
                })
                .collect::<Result<Vec<_>>>()?
        }
        None => {
            let teacher = FoundationModel::load(get("--teacher-checkpoint")?, Device::Cpu)
                .context("--teacher-checkpoint must be a FoundationModel checkpoint")?;
            teacher_labelled_records(&teacher, &inputs, config.teacher_batch_size)?
        }
    };
    eprintln!(
        "teacher labels for {} peptides ready in {:.0}s",
        records.len(),
        t.elapsed().as_secs_f64()
    );
    let output = Path::new(get("--output")?);
    let train = || distill_from_records(records, student, &config, output, Device::Cpu);
    let summary = match options.get("--train-threads") {
        Some(n) => rayon::ThreadPoolBuilder::new()
            .num_threads(n.parse().context("--train-threads must be a number")?)
            .build()?
            .install(train)?,
        None => train()?,
    };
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
