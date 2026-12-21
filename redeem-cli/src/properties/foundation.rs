use crate::properties::inference::input::PropertyInferenceConfig;
use crate::properties::train::input::PropertyTrainConfig;
use anyhow::{Context, Result};
use redeem_foundation::{
    BenchmarkManifest, CorpusConfig, Model, Partition, Spectrum, SplitConfig, SplitMode,
    TrainingConfig, load_foundation_corpus, load_foundation_records_from_run_partition,
    train_foundation_model,
};
use redeem_nn::device::get_device;
use serde::Deserialize;
use std::fs;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

pub fn run_training(config: &PropertyTrainConfig) -> Result<()> {
    if config.train_data.trim().is_empty() {
        anyhow::bail!("foundation training requires train_data to point to a prepared run YAML");
    }
    if config.validation_data.is_some() {
        anyhow::bail!(
            "foundation training gets TRAIN/Validation assignments from the prepared benchmark manifest; validation_data must be omitted"
        );
    }

    let training = config.foundation.clone().unwrap_or_else(|| TrainingConfig {
        batch_size: config.batch_size,
        learning_rate: f64::from(config.learning_rate),
        epochs: config.epochs,
        early_stopping_patience: config.early_stopping_patience,
        ..TrainingConfig::default()
    });
    let device = get_device(&config.device)?;
    let summary = train_foundation_model(
        &config.train_data,
        &config.output_file,
        training,
        config.checkpoint_file.as_deref().map(Path::new),
        device,
    )?;

    println!("foundation_training=PASS");
    println!("completed_epochs={}", summary.completed_epochs);
    println!("best_validation_loss={:.8}", summary.best_validation_loss);
    println!("checkpoint={}", summary.checkpoint.display());
    println!(
        "validation_metrics={}",
        summary.validation_metrics.display()
    );
    Ok(())
}

pub fn run_inference(config: &PropertyInferenceConfig) -> Result<()> {
    match config.foundation_backend.as_str() {
        "unified" => {}
        other => anyhow::bail!("unsupported foundation backend '{other}'"),
    }
    if config.model_path.trim().is_empty() {
        anyhow::bail!(
            "foundation inference requires model_path to point to a checkpoint directory"
        );
    }
    if config.inference_data.trim().is_empty() {
        anyhow::bail!(
            "foundation inference requires inference_data to point to a prepared run YAML"
        );
    }
    if config.batch_size == 0 {
        anyhow::bail!("foundation inference batch_size must be positive");
    }

    let partition = match config.foundation_partition.as_str() {
        "train" => Partition::Train,
        "validation" => Partition::Validation,
        "test" => anyhow::bail!(
            "foundation properties inference keeps the historical test partition closed"
        ),
        other => anyhow::bail!(
            "unsupported foundation inference partition '{other}'; use train or validation"
        ),
    };
    let device = get_device(&config.device)?;
    if matches!(config.foundation_max_records, Some(0)) {
        anyhow::bail!("foundation inference max records must be positive");
    }

    let mut model = Model::load(&config.model_path, device)?;
    if let Some(decode) = config.foundation_inverse_decode.clone() {
        println!(
            "inverse_decode beam_width={} enforce_precursor_mass={} mass_tolerance_da={} min_residues={} length_norm_power={} max_candidates={}",
            decode.beam_width,
            decode.enforce_precursor_mass,
            decode.mass_tolerance_da,
            decode.min_residues,
            decode.length_normalization_power,
            decode.max_candidates,
        );
        model.set_inverse_decode(decode);
    }
    let mut records =
        load_foundation_records_from_run_partition(&config.inference_data, partition)?;
    if config.foundation_spectra_only {
        records.retain(|record| Spectrum::from_training_record(record).is_some());
    }
    if let Some(limit) = config.foundation_max_records {
        records.truncate(limit);
    }
    if records.is_empty() {
        anyhow::bail!("foundation inference selection contains no records");
    }

    let output = File::create(&config.output_file)
        .with_context(|| format!("create foundation inference output {}", config.output_file))?;
    let mut writer = BufWriter::new(output);
    writeln!(
        writer,
        "record_index\tsequence\tcharge\tpredicted_rt\tpredicted_ccs\tpredicted_ms2\tinverse_mean_nll\tgeneration_succeeded\tgenerated_sequence\tgenerated_modifications"
    )?;

    let mut written = 0usize;
    for (chunk_index, chunk) in records.chunks(config.batch_size).enumerate() {
        let predictions = model.infer_records(chunk)?;
        for (row_index, (record, prediction)) in chunk.iter().zip(predictions).enumerate() {
            let record_index = chunk_index * config.batch_size + row_index;
            let ms2 = prediction
                .properties
                .ms2
                .as_ref()
                .map(serde_json::to_string)
                .transpose()?
                .unwrap_or_default();
            let generation_succeeded = prediction.generated_peptidoform.is_some();
            let (generated_sequence, generated_modifications) = prediction
                .generated_peptidoform
                .as_ref()
                .map(|peptide| {
                    (
                        peptide.sequence.clone(),
                        peptide
                            .modifications
                            .iter()
                            .map(|modification| modification.identity_label())
                            .collect::<Vec<_>>()
                            .join(";"),
                    )
                })
                .unwrap_or_default();
            writeln!(
                writer,
                "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                record_index,
                record.peptidoform.sequence,
                optional_display(record.context.charge),
                optional_float(prediction.properties.rt),
                optional_float(prediction.properties.ccs),
                ms2,
                optional_float(prediction.inverse_mean_nll),
                generation_succeeded,
                generated_sequence,
                generated_modifications,
            )?;
            written += 1;
        }
    }
    writer.flush()?;

    println!("foundation_inference=PASS");
    println!("partition={}", config.foundation_partition);
    println!("spectra_only={}", config.foundation_spectra_only);
    println!("records={written}");
    println!("output={}", config.output_file);
    Ok(())
}

fn optional_float(value: Option<f32>) -> String {
    value.map(|value| format!("{value:.8}")).unwrap_or_default()
}

fn optional_display<T: std::fmt::Display>(value: Option<T>) -> String {
    value.map(|value| value.to_string()).unwrap_or_default()
}

/// Minimal view of the prepared-run YAML: only the corpus assembly block is
/// needed to materialize records and build a benchmark manifest. Any sibling
/// keys (for example `benchmark_manifest`) are ignored.
#[derive(Debug, Deserialize)]
struct PrepareSource {
    corpus: CorpusConfig,
}

/// Options for [`run_prepare`], mirrored from the CLI arguments.
pub struct PrepareOptions<'a> {
    pub run_yaml: &'a str,
    pub output: &'a str,
    pub split_mode: SplitMode,
    pub validation_fraction: f64,
    pub test_fraction: f64,
    pub seed: u64,
    pub modified_only: bool,
}

/// Build a foundation benchmark manifest from a prepared-run YAML.
///
/// This loads the corpus exactly as training does (honoring the persisted
/// `loader.fragment_channels`, so the fingerprinted intensities match what
/// training will later validate), assigns a deterministic, group-disjoint
/// train/validation/test split, and writes the manifest TSV. It is the in-repo
/// replacement for the external prep harness and keeps preparation and training
/// on the same code path.
pub fn run_prepare(options: &PrepareOptions<'_>) -> Result<()> {
    if options.run_yaml.trim().is_empty() {
        anyhow::bail!("foundation prepare requires a prepared-run YAML path");
    }
    if options.output.trim().is_empty() {
        anyhow::bail!("foundation prepare requires an --output manifest path");
    }
    let split_config = SplitConfig {
        mode: options.split_mode,
        validation_fraction: options.validation_fraction,
        test_fraction: options.test_fraction,
        seed: options.seed,
    };
    split_config
        .validate()
        .context("invalid split configuration")?;

    let yaml = fs::read_to_string(options.run_yaml)
        .with_context(|| format!("read prepared-run YAML {}", options.run_yaml))?;
    let source: PrepareSource = serde_yaml::from_str(&yaml)
        .with_context(|| format!("parse prepared-run YAML {}", options.run_yaml))?;

    log::info!(
        "[ReDeeM::Properties] Preparing benchmark from {} ({} sources, fragment_channels={})",
        options.run_yaml,
        source.corpus.sources.len(),
        source.corpus.loader.fragment_channels
    );

    let corpus = load_foundation_corpus(&source.corpus).context("load foundation corpus")?;
    let manifest = corpus
        .build_benchmark_manifest(split_config, options.modified_only)
        .context("build benchmark manifest")?;
    manifest
        .write_tsv(options.output)
        .with_context(|| format!("write benchmark manifest {}", options.output))?;

    // Validate the manifest as training will actually see it: re-read the file
    // from disk (so any serialization round-trip issue, e.g. a fraction rounded
    // across the validity boundary, is caught here) and re-validate it against
    // the records it was built from. A prepared run can then never ship a
    // manifest that training would reject.
    let reloaded = BenchmarkManifest::read_tsv(options.output)
        .with_context(|| format!("re-read benchmark manifest {}", options.output))?;
    reloaded
        .validate_against_records(&corpus.records)
        .context("validate the written manifest against its own corpus")?;

    println!("foundation_prepare=PASS");
    println!("source_records={}", manifest.source_records);
    println!("selected_records={}", manifest.selected_records);
    println!(
        "fragment_channels={}",
        source.corpus.loader.fragment_channels
    );
    println!("split_mode={:?}", options.split_mode);
    println!("seed={}", options.seed);
    println!("manifest={}", options.output);
    Ok(())
}
