//! Minimal end-to-end training loop for [`FoundationModel`](super::runtime::FoundationModel).
//!
//! This is intentionally one training regime rather than another experiment ladder:
//! random initialization (or optional same-architecture warm start), one optimizer,
//! TRAIN-only normalization, Validation-only early stopping, and one checkpoint format.

use super::acquisition_context::pride_accession;
use super::auxiliary_supervision::{
    chemistry_summary_targets, conformation_proxy_targets_v0520, masked_bce_with_logits,
    masked_mse, pair_interaction_targets,
};
use super::causal::{foundation_causal_sequence_mean_nlls, foundation_causal_sequence_token_accuracy};
use super::ccs_alignment::fit_ccs_source_alignment;
use super::collate::{FoundationCollator, FoundationCollatorConfig, FoundationCorruptionConfig};
use super::corpus::{load_foundation_corpus, FoundationCorpus, FoundationCorpusConfig};
use super::data::{FoundationTrainingRecord, RetentionTimeObjective};
use super::diffusion::FOUNDATION_OPEN_PTM_MASS_SCALE_DA;
use super::epoch_sampling::{FoundationEpochSampler, FoundationEpochSamplingConfig};
use super::experiment::{
    build_foundation_benchmark_manifest, FoundationBenchmarkManifest, FoundationPartition,
};
use super::split::FoundationSplitConfig;
use super::loss::{
    contrastive_info_nce_loss, inverse_token_distillation_loss, multi_task_loss_with_distillation,
    FoundationDistillationConfig, FoundationLossWeights, FoundationMs2LossConfig,
    FoundationTargets, FoundationTeacherOutputs,
};
use super::mobility_consensus::{
    bruker_ccs_factor_from_values, build_train_consensus_supervision, deterministic_example_order,
    finite_mobility_ccs_indices, MobilityConsensusExample, MobilityConsensusSupervision,
};
use super::normalization::{
    FoundationRegressionNormalization, FoundationRegressionNormalizationStrategy,
    FoundationTargetNormalizationConfig,
};
use super::optimizer::{FoundationAdamW, FoundationAdamWConfig};
use super::runtime::{
    FoundationCheckpointMetadata, FoundationInverseDecodeConfig, FoundationModel,
    FoundationModelConfig,
};
use super::spectrum::FoundationSpectrum;
use super::telemetry::{
    FoundationTelemetryConfig, FoundationTelemetryWriter, TelemetryEpochContext,
};
use anyhow::{Context, Result};
use candle_core::{Device, Tensor};
use serde::{Deserialize, Serialize};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

/// Production training controller. `Joint` preserves the cleanup-era behavior;
/// `ResearchCurriculum` trains one random-init model with deterministic staged
/// property, representation, mobility, and inverse updates inspired by the
/// successful v0.35-v0.52 research program.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FoundationTrainingStrategy {
    #[default]
    Joint,
    ResearchCurriculum,
}

fn legacy_training_strategy() -> FoundationTrainingStrategy {
    FoundationTrainingStrategy::Joint
}

fn legacy_warmup_steps() -> usize {
    0
}
fn legacy_min_lr_ratio() -> f64 {
    1.0
}
fn legacy_max_gradient_norm() -> Option<f64> {
    None
}

/// Hyperparameters for the one supported end-to-end foundation training regime.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct FoundationTrainingConfig {
    pub model: FoundationModelConfig,
    pub batch_size: usize,
    pub learning_rate: f64,
    /// Update schedule. Historical configs deserialize as `joint`.
    #[serde(default = "legacy_training_strategy")]
    pub strategy: FoundationTrainingStrategy,
    /// Linear warmup updates before cosine decay. Historical configs use zero.
    #[serde(default = "legacy_warmup_steps")]
    pub warmup_steps: usize,
    /// Final/base LR ratio after cosine decay. Historical configs use one (constant LR).
    #[serde(default = "legacy_min_lr_ratio")]
    pub min_learning_rate_ratio: f64,
    /// Optional global gradient norm clip. Historical configs leave clipping disabled.
    #[serde(default = "legacy_max_gradient_norm")]
    pub max_gradient_norm: Option<f64>,
    /// Enable TRAIN-only source-aware Bruker mobility consensus in curriculum stage D.
    /// Missing field in historical JSON remains disabled (old direct-CCS stage).
    #[serde(default)]
    pub mobility_consensus_supervision: bool,
    /// v0.50 six-class residue-pair geometry/composition proxy.
    #[serde(default)]
    pub pair_auxiliary_weight: f64,
    /// v0.50 eight-component chemistry summary.
    #[serde(default)]
    pub chemistry_summary_weight: f64,
    /// v0.52 fourteen-component coarse conformation/charge proxy.
    #[serde(default)]
    pub conformation_proxy_weight: f64,
    pub epochs: usize,
    pub early_stopping_patience: usize,
    /// Do not early-stop before this many completed epochs. Historical configs use zero.
    #[serde(default)]
    pub early_stopping_min_epochs: usize,
    /// Minimum validation-loss improvement required to reset patience. Historical configs use zero.
    #[serde(default)]
    pub early_stopping_min_delta: f64,
    pub seed: u64,
    /// Opt-in CUDA device RNG seed, set once before model creation. It changes weight
    /// initialization and all later device-side random draws. `None` keeps Candle's
    /// fixed default (all historical runs), so only `seed` (data order) varied between them.
    #[serde(default)]
    pub init_seed: Option<u64>,
    /// Opt-in: also save `epoch_NNN` checkpoints after every epoch (learning curves).
    #[serde(default)]
    pub save_epoch_checkpoints: bool,
    /// Opt-in resume of an interrupted run from its `epoch_NNN` checkpoint (passed as the
    /// initial checkpoint, whose metadata must record `completed_epochs == N`). Epochs
    /// 1..=N are skipped: their data order is replayed only to rebuild the exposure report,
    /// and the LR schedule continues at the exact global update. AdamW moments are NOT
    /// restored (checkpoints do not store them), so they restart from zero with bias
    /// correction. `None` = normal training (all historical runs).
    #[serde(default)]
    pub resume_from_epoch: Option<usize>,
    /// Opt-in diagnostic: every N curriculum cycles, also compute one gradient per weighted
    /// loss term (extra backward passes, no parameter change) and log its global norm and
    /// cosine with the total gradient. `None` = off (all historical runs).
    #[serde(default)]
    pub term_gradient_probe_every: Option<usize>,
    /// Opt-in per-epoch telemetry dump (`<output>/telemetry/epoch_NNN.json`) for external
    /// dashboards: weight histograms, fixed Validation predictions, embeddings, and inverse
    /// spectrum-to-peptide cases. `None` = off (all historical runs).
    #[serde(default)]
    pub telemetry: Option<FoundationTelemetryConfig>,
    /// Opt-in task- and dataset-balanced TRAIN epoch order (see `epoch_sampling`).
    /// `None` = uniform shuffle of every TRAIN record (all historical runs).
    #[serde(default)]
    pub epoch_sampling: Option<FoundationEpochSamplingConfig>,
    /// PRIDE accessions (`PXD…`) whose records are removed from TRAIN, so their Validation
    /// records measure unseen datasets (and, under the sequence split, unseen peptides). The
    /// accession is read from each source's id/path. Empty = no holdout (all historical runs).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub holdout_accessions: Vec<String>,
    /// Opt-in: each epoch also evaluates Validation blind (no instrument, no NCE: what a caller
    /// that only knows the peptide and charge sends) into `validation_metrics_blind.tsv`.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub blind_validation: bool,
    /// Opt-in: with `max_validation_batches`, the per-epoch native-unit metrics (and blind
    /// metrics) use `max_validation_batches * batch_size` Validation records spread evenly over
    /// the whole partition instead of its first records. Validation is in corpus order, so the
    /// historical prefix covers only the first one or two sources (e.g. `openswath_finetuning`).
    /// The validation loss keeps the historical prefix. `false` = historical behaviour.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub spread_validation_metrics: bool,
    /// Opt-in with `spread_validation_metrics`: CCS labels are rare in Validation (about 40 of
    /// 2,048 spread records), so per-epoch CCS metrics are noise. When the spread sample holds
    /// fewer CCS-labelled records than this, CCS-labelled Validation records spread evenly over
    /// all of them are added and scored for CCS only (their RT and fragment labels are ignored,
    /// so RT/MS2 metrics keep the spread population), and the metric pass is extended to cover
    /// them. 0 = no floor.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub validation_metric_min_ccs_records: usize,
    /// Opt-in TRAIN-fit per-source CCS label alignment (see [`super::ccs_alignment`]): exact
    /// duplicate CCS labels of a later source are dropped from TRAIN, and every source sharing at
    /// least this many peptidoform/charge identities with other sources has its CCS labels (all
    /// partitions) rescaled onto the common frame. Writes `ccs_source_alignment.tsv`. 0 = off.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub ccs_source_alignment_min_shared: usize,
    /// Optional bounded smoke/debug mode; `None` trains the full partition.
    pub max_train_batches_per_epoch: Option<usize>,
    /// Opt-in v0.51/v0.52 training: two disjoint property batches per curriculum
    /// cycle. `None` retains the historical unified-trainer batch reuse.
    #[serde(default)]
    pub property_batch_size: Option<usize>,
    /// Opt-in research-curriculum Mobility-stage batch size (source-aware CCS consensus
    /// examples per cycle). `None` keeps the historical value `batch_size` (all earlier runs).
    #[serde(default)]
    pub mobility_batch_size: Option<usize>,
    /// Optional bounded validation mode; `None` evaluates the full partition.
    pub max_validation_batches: Option<usize>,
    /// Maximum number of spectrum-bearing Validation records used for teacher-forced inverse and retrieval metrics per epoch.
    /// Set to zero to disable inverse evaluation metrics without changing the training objective.
    pub inverse_evaluation_records: usize,
    /// Maximum number of spectrum-bearing Validation records decoded greedily per epoch.
    /// Set to zero to disable free-generation metrics while retaining teacher-forced inverse metrics.
    pub generation_evaluation_records: usize,
    pub forward_loss_weights: FoundationLossWeights,
    pub ms2_loss: FoundationMs2LossConfig,
    /// Optional checkpoint directory whose validated target-normalization statistics are frozen for this run.
    /// `None` preserves historical TRAIN-only fitting.
    #[serde(default)]
    pub normalization_checkpoint: Option<PathBuf>,
    /// Optional frozen teacher checkpoint used for RT/CCS/MS2 distillation.
    #[serde(default)]
    pub teacher_checkpoint: Option<PathBuf>,
    /// Optional teacher checkpoint used to initialize shared student tensors.
    /// Teacher-only layers are ignored and unmatched student tensors keep their
    /// random initialization.
    #[serde(default)]
    pub teacher_initialization_checkpoint: Option<PathBuf>,
    /// Architecture of the frozen teacher. When omitted, the student architecture is used.
    #[serde(default)]
    pub teacher_model: Option<FoundationModelConfig>,
    /// Weights for optional frozen-teacher distillation terms.
    #[serde(default)]
    pub distillation: FoundationDistillationConfig,
    pub peptide_contrastive_weight: f64,
    pub inverse_weight: f64,
    pub inverse_ptm_mass_weight: f64,
    pub cross_modal_alignment_weight: f64,
    pub contrastive_temperature: f64,
    pub corruption: FoundationCorruptionConfig,
    /// Inference-time decoding policy applied to the inverse (spectrum -> peptide)
    /// generation probes during validation and telemetry. Defaults to greedy.
    #[serde(default)]
    pub inverse_decode: FoundationInverseDecodeConfig,
    /// Scheduled-sampling probability for the inverse (spectrum -> peptide)
    /// decoder: at each prefix position, the model's own predicted residue is
    /// fed back instead of the ground-truth residue with this probability during
    /// training. `0.0` (default) is pure teacher forcing. Reduces exposure bias
    /// so free generation resists the greedy early-EOS collapse. Only residue
    /// tokens are substituted; PTM/terminal tokens stay ground-truth.
    #[serde(default)]
    pub inverse_scheduled_sampling_probability: f64,
}

impl Default for FoundationTrainingConfig {
    fn default() -> Self {
        Self {
            model: FoundationModelConfig::default(),
            batch_size: 32,
            learning_rate: 2.0e-5,
            strategy: FoundationTrainingStrategy::ResearchCurriculum,
            warmup_steps: 500,
            min_learning_rate_ratio: 0.10,
            max_gradient_norm: Some(1.0),
            mobility_consensus_supervision: true,
            pair_auxiliary_weight: 0.10,
            chemistry_summary_weight: 0.10,
            conformation_proxy_weight: 0.10,
            epochs: 20,
            early_stopping_patience: 4,
            early_stopping_min_epochs: 0,
            early_stopping_min_delta: 0.0,
            seed: 20_261_006,
            init_seed: None,
            save_epoch_checkpoints: false,
            resume_from_epoch: None,
            term_gradient_probe_every: None,
            telemetry: None,
            epoch_sampling: None,
            holdout_accessions: Vec::new(),
            blind_validation: false,
            spread_validation_metrics: false,
            validation_metric_min_ccs_records: 0,
            ccs_source_alignment_min_shared: 0,
            max_train_batches_per_epoch: None,
            property_batch_size: None,
            mobility_batch_size: None,
            max_validation_batches: None,
            inverse_evaluation_records: 256,
            generation_evaluation_records: 16,
            forward_loss_weights: FoundationLossWeights {
                rt: 1.0,
                ccs: 1.0,
                ms2: 1.0,
                masked_residue: 0.10,
                chemistry: 0.10,
                contrastive: 0.0,
            },
            ms2_loss: FoundationMs2LossConfig {
                pointwise_weight: 1.0,
                cosine_weight: 0.25,
                pearson_weight: 0.25,
                cosine_epsilon: 1.0e-8,
            },
            normalization_checkpoint: None,
            teacher_checkpoint: None,
            teacher_initialization_checkpoint: None,
            teacher_model: None,
            distillation: FoundationDistillationConfig::default(),
            peptide_contrastive_weight: 0.10,
            inverse_weight: 1.0,
            inverse_ptm_mass_weight: 0.10,
            cross_modal_alignment_weight: 0.10,
            contrastive_temperature: 0.10,
            corruption: FoundationCorruptionConfig::default(),
            inverse_decode: FoundationInverseDecodeConfig::default(),
            inverse_scheduled_sampling_probability: 0.0,
        }
    }
}

impl FoundationTrainingConfig {
    pub fn validate(&self) -> Result<()> {
        if self.batch_size == 0 || self.epochs == 0 || self.early_stopping_patience == 0 {
            anyhow::bail!(
                "foundation batch_size, epochs, and early_stopping_patience must be positive"
            );
        }
        if self.early_stopping_min_epochs > self.epochs {
            anyhow::bail!("foundation early_stopping_min_epochs must not exceed epochs");
        }
        if !(self.early_stopping_min_delta >= 0.0 && self.early_stopping_min_delta.is_finite()) {
            anyhow::bail!("foundation early_stopping_min_delta must be finite and non-negative");
        }
        if !(self.learning_rate > 0.0 && self.learning_rate.is_finite()) {
            anyhow::bail!("foundation learning_rate must be positive and finite");
        }
        if !(self.min_learning_rate_ratio > 0.0
            && self.min_learning_rate_ratio <= 1.0
            && self.min_learning_rate_ratio.is_finite())
        {
            anyhow::bail!("foundation min_learning_rate_ratio must be finite and in (0, 1]");
        }
        if let Some(max_norm) = self.max_gradient_norm {
            if !(max_norm > 0.0 && max_norm.is_finite()) {
                anyhow::bail!("foundation max_gradient_norm must be positive and finite");
            }
        }
        if let Some(sampling) = &self.epoch_sampling {
            sampling.validate()?;
        }
        if let Some(telemetry) = &self.telemetry {
            telemetry.validate()?;
        }
        if self.term_gradient_probe_every == Some(0) {
            anyhow::bail!("foundation term_gradient_probe_every must be positive when set");
        }
        if let Some(resume) = self.resume_from_epoch {
            if resume == 0 || resume >= self.epochs {
                anyhow::bail!(
                    "foundation resume_from_epoch must be in 1..epochs ({}); got {resume}",
                    self.epochs
                );
            }
        }
        for (name, value) in [
            (
                "max_train_batches_per_epoch",
                self.max_train_batches_per_epoch,
            ),
            ("max_validation_batches", self.max_validation_batches),
            ("property_batch_size", self.property_batch_size),
            ("mobility_batch_size", self.mobility_batch_size),
        ] {
            if matches!(value, Some(0)) {
                anyhow::bail!("foundation {name} must be positive when set");
            }
        }
        if self.strategy == FoundationTrainingStrategy::ResearchCurriculum
            && self
                .property_batch_size
                .is_some_and(|size| size < self.batch_size)
        {
            anyhow::bail!("research property_batch_size must be at least batch_size");
        }
        self.model.validate()?;
        if self.strategy == FoundationTrainingStrategy::ResearchCurriculum
            && (self.pair_auxiliary_weight > 0.0
                || self.chemistry_summary_weight > 0.0
                || self.conformation_proxy_weight > 0.0)
            && (!self.model.auxiliary_supervision_heads
                || self.model.peptide_backbone
                    != super::runtime::FoundationPeptideBackbone::ResiduePairTaskTokens)
        {
            anyhow::bail!(
                "research auxiliary losses require a residue-pair backbone with auxiliary supervision heads"
            );
        }
        if self.strategy == FoundationTrainingStrategy::ResearchCurriculum
            && self.conformation_proxy_weight > 0.0
            && (!self.model.specialists.enabled || !self.model.specialists.mobility_ccs)
        {
            anyhow::bail!("conformation auxiliary requires the native mobility specialist");
        }
        for (name, value) in [
            ("rt", self.forward_loss_weights.rt),
            ("ccs", self.forward_loss_weights.ccs),
            ("ms2", self.forward_loss_weights.ms2),
            ("masked_residue", self.forward_loss_weights.masked_residue),
            ("chemistry", self.forward_loss_weights.chemistry),
        ] {
            if !(value >= 0.0 && value.is_finite()) {
                anyhow::bail!(
                    "foundation forward loss weight {name} must be finite and non-negative"
                );
            }
        }
        for (name, value) in [
            (
                "residue_mask_probability",
                self.corruption.residue_mask_probability,
            ),
            (
                "chemistry_mask_probability",
                self.corruption.chemistry_mask_probability,
            ),
            (
                "instrument_unknown_probability",
                self.corruption.instrument_unknown_probability,
            ),
            ("nce_drop_probability", self.corruption.nce_drop_probability),
            ("blind_probability", self.corruption.blind_probability),
        ] {
            if !(0.0..=1.0).contains(&value) {
                anyhow::bail!("foundation corruption {name} must be in [0, 1]");
            }
        }
        if !(0.0..1.0).contains(&self.corruption.instrument_coarsen_probability) {
            anyhow::bail!("foundation corruption instrument_coarsen_probability must be in [0, 1)");
        }
        for (name, value) in [
            ("pair_auxiliary_weight", self.pair_auxiliary_weight),
            ("chemistry_summary_weight", self.chemistry_summary_weight),
            ("conformation_proxy_weight", self.conformation_proxy_weight),
            (
                "peptide_contrastive_weight",
                self.peptide_contrastive_weight,
            ),
            ("inverse_weight", self.inverse_weight),
            ("inverse_ptm_mass_weight", self.inverse_ptm_mass_weight),
            (
                "cross_modal_alignment_weight",
                self.cross_modal_alignment_weight,
            ),
        ] {
            if !(value >= 0.0 && value.is_finite()) {
                anyhow::bail!("foundation {name} must be finite and non-negative");
            }
        }
        if !(self.contrastive_temperature > 0.0 && self.contrastive_temperature.is_finite()) {
            anyhow::bail!("foundation contrastive_temperature must be positive and finite");
        }
        if !(0.0..=1.0).contains(&self.inverse_scheduled_sampling_probability) {
            anyhow::bail!(
                "foundation inverse_scheduled_sampling_probability must be in [0, 1]"
            );
        }
        self.ms2_loss.validate()?;
        self.distillation.validate().map_err(anyhow::Error::msg)?;
        if self.distillation.embedding_weight > 0.0 && self.teacher_checkpoint.is_none() {
            anyhow::bail!("foundation distillation embedding_weight requires teacher_checkpoint");
        }
        Ok(())
    }
}

/// Minimal subset of the historical prepared-run YAML needed by production training.
#[derive(Debug, Clone, Deserialize)]
struct FoundationTrainingSource {
    corpus: FoundationCorpusConfig,
    /// Prebuilt benchmark manifest. Optional when `benchmark_build` is set so that
    /// small-corpus smoke runs do not need a full-corpus manifest.
    #[serde(default)]
    benchmark_manifest: Option<PathBuf>,
    /// Opt-in: build the benchmark split from the loaded corpus instead of reading a
    /// prebuilt manifest. Because the manifest is derived from exactly the records the
    /// loader produced, source-record counts and fingerprints match by construction,
    /// which unblocks small-corpus smoke runs (QAT, pruning, distillation experiments).
    #[serde(default)]
    benchmark_build: Option<FoundationBenchmarkBuildSpec>,
}

/// Opt-in specification to derive a benchmark manifest from the loaded corpus.
#[derive(Debug, Clone, Deserialize)]
struct FoundationBenchmarkBuildSpec {
    /// Deterministic split configuration (defaults to the standard sequence split).
    #[serde(default)]
    split: FoundationSplitConfig,
    /// Restrict the benchmark selection to modified records.
    #[serde(default)]
    modified_only: bool,
    /// Optional path to persist the generated manifest for provenance. Defaults to
    /// `benchmark_manifest` when that field is also set.
    #[serde(default)]
    write_to: Option<PathBuf>,
}

/// Load materialized foundation records from the same prepared-run YAML used by training.
pub fn load_foundation_records_from_run(
    run_yaml: impl AsRef<Path>,
) -> Result<Vec<FoundationTrainingRecord>> {
    let (_, records) = load_foundation_run(run_yaml)?;
    Ok(records)
}

/// Load only one benchmark partition from a prepared run.
///
/// This keeps engineering inference/evaluation from silently consuming protected
/// partitions simply because they share the same materialized corpus.
pub fn load_foundation_records_from_run_partition(
    run_yaml: impl AsRef<Path>,
    partition: FoundationPartition,
) -> Result<Vec<FoundationTrainingRecord>> {
    let (benchmark, records) = load_foundation_run(run_yaml)?;
    let indices = benchmark.partition_indices(partition);
    if indices.is_empty() {
        anyhow::bail!("foundation requested partition contains no records");
    }
    indices
        .into_iter()
        .map(|index| {
            records.get(index).cloned().ok_or_else(|| {
                anyhow::anyhow!("foundation benchmark record index {index} is out of range")
            })
        })
        .collect()
}

fn load_foundation_run(
    run_yaml: impl AsRef<Path>,
) -> Result<(FoundationBenchmarkManifest, Vec<FoundationTrainingRecord>)> {
    let run_yaml = run_yaml.as_ref();
    let source: FoundationTrainingSource = serde_yaml::from_str(
        &fs::read_to_string(run_yaml)
            .with_context(|| format!("read foundation run YAML {}", run_yaml.display()))?,
    )
    .with_context(|| format!("parse foundation run YAML {}", run_yaml.display()))?;
    let mut corpus = load_foundation_corpus(&source.corpus)?;
    // Manifests fingerprint records as loaded; structured acquisition context is applied
    // only after the benchmark is read or built, so both paths agree on fingerprints.
    let benchmark = resolve_foundation_benchmark(&source, &corpus.records)?;
    corpus.apply_acquisition_context();
    Ok((benchmark, corpus.records))
}

/// Read a prebuilt benchmark manifest, or build one from the loaded corpus when the
/// run opts in via `benchmark_build`. Building from the corpus keeps source-record
/// counts and fingerprints consistent by construction, which is what lets small-corpus
/// smoke runs proceed without a full-corpus manifest.
fn resolve_foundation_benchmark(
    source: &FoundationTrainingSource,
    records: &[FoundationTrainingRecord],
) -> Result<FoundationBenchmarkManifest> {
    match &source.benchmark_build {
        Some(spec) => {
            let benchmark = build_foundation_benchmark_manifest(
                records,
                spec.split.clone(),
                spec.modified_only,
            )
            .context("build foundation benchmark manifest from corpus")?;
            if let Some(path) = spec.write_to.as_ref().or(source.benchmark_manifest.as_ref()) {
                benchmark
                    .write_tsv(path)
                    .with_context(|| format!("write generated benchmark {}", path.display()))?;
            }
            // Derived from these exact records, so this always holds; kept as a guard
            // against future divergence between build and validate.
            benchmark.validate_against_records(records)?;
            Ok(benchmark)
        }
        None => {
            let path = source.benchmark_manifest.as_ref().context(
                "foundation run requires either `benchmark_manifest` or `benchmark_build`",
            )?;
            let benchmark = FoundationBenchmarkManifest::read_tsv(path)
                .with_context(|| format!("read benchmark {}", path.display()))?;
            benchmark.validate_against_records(records)?;
            Ok(benchmark)
        }
    }
}

/// One epoch's aggregate optimization/evaluation losses.
#[derive(Debug, Clone, Copy, Default)]
pub struct FoundationEpochLosses {
    pub total: f64,
    pub forward: f64,
    pub inverse: f64,
    pub inverse_ptm_mass: f64,
    pub peptide_contrastive: f64,
    pub cross_modal_alignment: f64,
    pub batches: usize,
}

impl FoundationEpochLosses {
    fn add(&mut self, value: BatchLossScalars) {
        self.total += f64::from(value.total);
        self.forward += f64::from(value.forward);
        self.inverse += f64::from(value.inverse.unwrap_or(0.0));
        self.inverse_ptm_mass += f64::from(value.inverse_ptm_mass.unwrap_or(0.0));
        self.peptide_contrastive += f64::from(value.peptide_contrastive.unwrap_or(0.0));
        self.cross_modal_alignment += f64::from(value.cross_modal_alignment.unwrap_or(0.0));
        self.batches += 1;
    }

    fn means(mut self) -> Self {
        if self.batches > 0 {
            let n = self.batches as f64;
            self.total /= n;
            self.forward /= n;
            self.inverse /= n;
            self.inverse_ptm_mass /= n;
            self.peptide_contrastive /= n;
            self.cross_modal_alignment /= n;
        }
        self
    }
}

#[derive(Debug, Clone)]
pub struct FoundationTrainingSummary {
    pub completed_epochs: usize,
    pub best_validation_loss: f64,
    pub checkpoint: PathBuf,
    pub validation_metrics: PathBuf,
}

/// Native-unit and inverse-task diagnostics for one Validation pass.
#[derive(Debug, Clone, Copy, Default)]
pub struct FoundationEvaluationMetrics {
    pub records: usize,
    pub rt_count: usize,
    pub rt_mae_native: Option<f64>,
    pub rt_rmse_native: Option<f64>,
    pub ccs_count: usize,
    pub ccs_mae: Option<f64>,
    pub ccs_rmse: Option<f64>,
    /// Signed mean error (prediction - target), in CCS units.
    pub ccs_bias: Option<f64>,
    /// Median and mean of `|prediction - target| / target`, in percent: comparable across
    /// charges and with published CCS predictors, unlike the absolute error.
    pub ccs_median_relative_error_pct: Option<f64>,
    pub ccs_mean_relative_error_pct: Option<f64>,
    /// Median relative error (percent) for precursor charge 2, 3 and 4 or higher.
    pub ccs_median_relative_error_pct_z2: Option<f64>,
    pub ccs_median_relative_error_pct_z3: Option<f64>,
    pub ccs_median_relative_error_pct_z4plus: Option<f64>,
    pub ms2_point_count: usize,
    pub ms2_rmse: Option<f64>,
    pub ms2_spectrum_count: usize,
    pub ms2_cosine_similarity: Option<f64>,
    pub ms2_spectral_angle: Option<f64>,
    pub ms2_pearson: Option<f64>,
    pub inverse_sequence_count: usize,
    pub inverse_mean_nll: Option<f64>,
    pub inverse_teacher_forced_token_accuracy: Option<f64>,
    pub inverse_teacher_forced_sequence_exact_rate: Option<f64>,
    pub inverse_ptm_site_count: usize,
    pub inverse_ptm_mass_rmse_da: Option<f64>,
    pub retrieval_queries: usize,
    pub retrieval_top1_accuracy: Option<f64>,
    pub retrieval_mrr: Option<f64>,
    pub generation_attempts: usize,
    pub generation_success_rate: Option<f64>,
    pub generation_sequence_exact_rate: Option<f64>,
    pub generation_sequence_il_equivalent_rate: Option<f64>,
    pub generation_mean_length: Option<f64>,
}

fn resolve_target_normalization(
    checkpoint: Option<&Path>,
    records: &[FoundationTrainingRecord],
    train_indices: &[usize],
    rt_objective: RetentionTimeObjective,
) -> Result<FoundationTargetNormalizationConfig> {
    if let Some(checkpoint) = checkpoint {
        let metadata_path = checkpoint.join("metadata.yaml");
        let metadata: FoundationCheckpointMetadata = serde_yaml::from_str(
            &fs::read_to_string(&metadata_path)
                .with_context(|| format!("read normalization checkpoint metadata {}", metadata_path.display()))?,
        )
        .with_context(|| format!("parse normalization checkpoint metadata {}", metadata_path.display()))?;
        metadata.target_normalization.validate().map_err(anyhow::Error::msg)?;
        if metadata.model.rt_objective != rt_objective {
            anyhow::bail!(
                "normalization checkpoint RT objective {:?} does not match training objective {:?}",
                metadata.model.rt_objective,
                rt_objective
            );
        }
        eprintln!(
            "foundation_target_normalization source=checkpoint:{} rt_objective={:?}",
            metadata_path.display(), rt_objective
        );
        return Ok(metadata.target_normalization);
    }

    let mut normalization = FoundationTargetNormalizationConfig {
        rt: FoundationRegressionNormalization {
            strategy: FoundationRegressionNormalizationStrategy::TrainStandardize,
            ..FoundationRegressionNormalization::default()
        },
        ccs: FoundationRegressionNormalization {
            strategy: FoundationRegressionNormalizationStrategy::TrainStandardize,
            ..FoundationRegressionNormalization::default()
        },
    };
    normalization.resolve_from_training_partition(records, train_indices, rt_objective)?;
    eprintln!("foundation_target_normalization source=train_partition rt_objective={rt_objective:?}");
    Ok(normalization)
}

struct BatchLoss {
    total: Tensor,
    scalars: BatchLossScalars,
    /// Weighted loss terms whose sum is `total`. They are tensor handles into the same
    /// graph, so collecting them adds no compute. Used only by the opt-in gradient probe.
    terms: Vec<(&'static str, Tensor)>,
}

#[derive(Debug, Clone, Copy, Default)]
struct BatchLossScalars {
    total: f32,
    forward: f32,
    inverse: Option<f32>,
    inverse_ptm_mass: Option<f32>,
    peptide_contrastive: Option<f32>,
    cross_modal_alignment: Option<f32>,
}

/// Train a foundation model from a prepared run YAML.
///
/// `initial_checkpoint` is model-only warm start for the same stable architecture.
/// Omit it for true random initialization.
pub fn train_foundation_model(
    run_yaml: impl AsRef<Path>,
    output_dir: impl AsRef<Path>,
    training: FoundationTrainingConfig,
    initial_checkpoint: Option<&Path>,
    device: Device,
) -> Result<FoundationTrainingSummary> {
    training.validate()?;
    let run_yaml = run_yaml.as_ref();
    let output_dir = output_dir.as_ref();
    if output_dir.exists()
        && fs::read_dir(output_dir)
            .with_context(|| format!("read foundation output {}", output_dir.display()))?
            .next()
            .is_some()
    {
        anyhow::bail!(
            "foundation training requires a fresh output directory: {}",
            output_dir.display()
        );
    }

    let source: FoundationTrainingSource = serde_yaml::from_str(
        &fs::read_to_string(run_yaml)
            .with_context(|| format!("read foundation run YAML {}", run_yaml.display()))?,
    )
    .with_context(|| format!("parse foundation run YAML {}", run_yaml.display()))?;
    // `fragment_channels` is persisted in the prepared corpus's loader config so
    // that benchmark preparation and every prepared-run load normalize fragment
    // intensities over the same channel set. Because `foundation_record_fingerprint`
    // hashes per-channel intensities, loading with a different count here would
    // change the fingerprints and make the prepared benchmark manifest reject the
    // corpus before training. Require the model's channel count to match the
    // persisted one instead of silently overriding it, so a stale manifest fails
    // loudly with an actionable message rather than mis-normalizing targets.
    let loader_channels = source.corpus.loader.fragment_channels;
    let model_channels = training.model.peptide.ms2_fragment_channels;
    if loader_channels != model_channels {
        anyhow::bail!(
            "fragment channel mismatch: prepared corpus normalized for {loader_channels} MS2 \
             channel(s) but the model expects {model_channels}; regenerate the prepared run and \
             its benchmark manifest with loader.fragment_channels = {model_channels}"
        );
    }
    let mut corpus = load_foundation_corpus(&source.corpus)?;
    let benchmark = resolve_foundation_benchmark(&source, &corpus.records)?;
    // Manifests fingerprint records as loaded; structured acquisition context comes after.
    corpus.apply_acquisition_context();

    let mut train_indices = partition_indices(&benchmark, FoundationPartition::Train);
    if !training.holdout_accessions.is_empty() {
        let held_out = holdout_train_records(&corpus, &training.holdout_accessions)?;
        train_indices.retain(|index| !held_out.contains(index));
    }
    let validation_indices = partition_indices(&benchmark, FoundationPartition::Validation);
    if train_indices.is_empty() || validation_indices.is_empty() {
        anyhow::bail!(
            "foundation training requires non-empty TRAIN and Validation partitions; observed train={} validation={}",
            train_indices.len(),
            validation_indices.len()
        );
    }
    // Before target normalization, the CCS floor and the epoch sampler, which all read CCS labels.
    let ccs_alignment = (training.ccs_source_alignment_min_shared > 0).then(|| {
        let alignment = fit_ccs_source_alignment(
            &corpus.records,
            &corpus.provenance,
            &train_indices,
            training.ccs_source_alignment_min_shared,
        );
        let rescaled = alignment.apply(&mut corpus.records, &corpus.provenance);
        for (source, fit) in alignment.sources.iter().filter(|(_, f)| f.aligned || f.duplicate_records > 0) {
            eprintln!(
                "foundation_ccs_alignment source={source} group={} train_ccs={} duplicates_dropped={} shared={} scale={:.6}",
                fit.group, fit.train_ccs_records, fit.duplicate_records, fit.shared_identities, fit.scale()
            );
        }
        eprintln!(
            "foundation_ccs_alignment_total sources={} aligned={} rescaled_labels={rescaled} duplicates_dropped={}",
            alignment.sources.len(),
            alignment.sources.values().filter(|f| f.aligned).count(),
            alignment.duplicate_records()
        );
        alignment
    });
    // TRAIN records longer than the encoder's max_sequence_len cannot be featurized (production
    // run 49351856 failed in epoch 8 on a 70-residue peptide). They stay in the TRAIN partition
    // for target normalization, the mobility consensus fit and the resume replay (so the target
    // space and the historical shuffle are unchanged) and are only removed from each live epoch's
    // order, from the balanced sampler's pool and from the mobility consensus examples.
    let max_sequence_len = training.model.peptide.max_sequence_len;
    let fits_encoder = |index: usize| {
        corpus.records[index].peptidoform.sequence.chars().count() <= max_sequence_len
    };
    let live_train_indices: Vec<usize> = train_indices
        .iter()
        .copied()
        .filter(|&index| fits_encoder(index))
        .collect();
    // Records for the per-epoch native-unit (and blind) metrics.
    // `ccs_floor_indices`: records added by the CCS floor, scored for CCS only.
    let (metric_indices, ccs_floor_indices): (Vec<usize>, std::collections::HashSet<usize>) = match (
        training.spread_validation_metrics,
        training.max_validation_batches,
    ) {
        (true, Some(batches)) => {
            let fitting: Vec<usize> = validation_indices
                .iter()
                .copied()
                .filter(|&index| fits_encoder(index))
                .collect();
            let mut sample = spread_sample(&fitting, batches.saturating_mul(training.batch_size));
            let added = add_ccs_floor(
                &mut sample,
                &fitting,
                &corpus.records,
                training.validation_metric_min_ccs_records,
            );
            (sample, added)
        }
        _ => (validation_indices.clone(), Default::default()),
    };
    // Records added by a CCS floor grow the spread sample past `max_validation_batches`: cover
    // all of it then. Without added records the configured cap applies unchanged.
    let metric_max_batches = match ccs_floor_indices.is_empty() {
        true => training.max_validation_batches,
        false => Some(metric_indices.len().div_ceil(training.batch_size.max(1))),
    };
    eprintln!(
        "foundation_validation_metrics records={} ccs_records={}",
        metric_indices.len(),
        metric_indices
            .iter()
            .filter(|&&i| has_ccs_label(&corpus.records[i]))
            .count()
    );
    eprintln!(
        "foundation_train_overlength_skipped records={} max_sequence_len={max_sequence_len}",
        train_indices.len() - live_train_indices.len()
    );
    // Built before any model or output initialisation so a share/partition mismatch fails
    // without leaving a non-empty output directory behind.
    let sampler = training
        .epoch_sampling
        .as_ref()
        .map(|config| {
            FoundationEpochSampler::new(
                config,
                &live_train_indices,
                &corpus.records,
                &corpus.provenance,
            )
        })
        .transpose()?;
    if let Some(sampler) = &sampler {
        for (bucket, families, records) in &sampler.summary {
            eprintln!("foundation_epoch_sampling bucket={bucket} families={families} train_records={records}");
        }
    }

    let rt_objective = training.model.rt_objective;
    let normalization = resolve_target_normalization(
        training.normalization_checkpoint.as_deref(),
        &corpus.records,
        &train_indices,
        rt_objective,
    )?;

    let mut model_config = training.model.clone();
    apply_corpus_instrument_vocabulary(&mut model_config.peptide, &source.corpus, &corpus);
    if let Some(init_seed) = training.init_seed {
        if !device.is_cuda() {
            anyhow::bail!("foundation init_seed is supported on CUDA only");
        }
        device.set_seed(init_seed)?;
    }
    let mut model = FoundationModel::new(
        model_config.clone(),
        normalization,
        corpus.instrument_names.clone(),
        device.clone(),
    )?;
    if let Some(checkpoint) = training.teacher_initialization_checkpoint.as_ref() {
        let report = model.load_compatible_weights(checkpoint)?;
        eprintln!(
            "foundation_teacher_initialization loaded={} missing_student={} shape_mismatches={} ignored_teacher={}",
            report.loaded_variables,
            report.missing_student_variables,
            report.shape_mismatches,
            report.ignored_teacher_variables
        );
    }
    if let Some(checkpoint) = initial_checkpoint {
        model.load_weights(checkpoint)?;
    }
    // The inverse generation probes (validation + telemetry) honor the configured
    // decoding policy; greedy by default, beam/mass when enabled.
    model.set_inverse_decode(training.inverse_decode.clone());
    let teacher = if let Some(checkpoint) = training.teacher_checkpoint.as_ref() {
        let mut teacher_model_config = training
            .teacher_model
            .clone()
            .unwrap_or_else(|| model_config.clone());
        apply_corpus_instrument_vocabulary(
            &mut teacher_model_config.peptide,
            &source.corpus,
            &corpus,
        );
        let mut teacher = FoundationModel::new(
            teacher_model_config,
            normalization.clone(),
            corpus.instrument_names.clone(),
            device.clone(),
        )?;
        teacher.load_weights(checkpoint).with_context(|| {
            format!(
                "load foundation teacher checkpoint {}",
                checkpoint.display()
            )
        })?;
        if training.distillation.inverse_token_weight > 0.0
            && teacher.config().inverse.max_tokens != model_config.inverse.max_tokens
        {
            anyhow::bail!(
                "inverse token distillation requires teacher and student to share inverse.max_tokens (teacher {}, student {})",
                teacher.config().inverse.max_tokens,
                model_config.inverse.max_tokens
            );
        }
        Some(teacher)
    } else {
        None
    };
    let start_epoch = match training.resume_from_epoch {
        None => 0,
        Some(resume) => {
            let checkpoint = initial_checkpoint.context(
                "foundation resume_from_epoch requires the epoch checkpoint as checkpoint_file",
            )?;
            let path = checkpoint.join("metadata.yaml");
            let metadata: super::runtime::FoundationCheckpointMetadata = serde_yaml::from_str(
                &fs::read_to_string(&path)
                    .with_context(|| format!("read resume metadata {}", path.display()))?,
            )?;
            if metadata.completed_epochs != resume {
                anyhow::bail!(
                    "foundation resume_from_epoch={resume} but checkpoint records completed_epochs={}",
                    metadata.completed_epochs
                );
            }
            resume
        }
    };

    // Fit the source affine/reliability model using TRAIN identities only.
    // Never refit on Validation; historical TEST and TRAIN-HOLDOUT stay closed.
    let mobility_consensus = if training.strategy == FoundationTrainingStrategy::ResearchCurriculum
        && training.mobility_consensus_supervision
    {
        let eligible = finite_mobility_ccs_indices(&corpus.records, &train_indices);
        if eligible.is_empty() {
            anyhow::bail!(
                "TRAIN contains no valid mobility/charge/mz records for curriculum mobility consensus"
            );
        }
        let mut fitted =
            build_train_consensus_supervision(&corpus.records, &corpus.provenance, &eligible)?;
        // Consensus targets are fitted on every eligible TRAIN record; examples whose
        // representative peptide cannot be featurized are dropped and the example metadata
        // (summary counts, mean weight, fingerprint) is recomputed for the retained set.
        fitted.retain_examples(&fits_encoder);
        eprintln!(
            "foundation_mobility_consensus_overlength_skipped examples={}",
            fitted.dropped_examples
        );
        if fitted.examples.is_empty() {
            anyhow::bail!("TRAIN produced no source-aware mobility consensus examples");
        }
        Some(fitted)
    } else {
        None
    };

    let train_collator = FoundationCollator::new(
        model_config.peptide.clone(),
        FoundationCollatorConfig {
            retention_time_objective: rt_objective,
            corruption: training.corruption,
        },
    )?;
    // Research-curriculum property/mobility/inverse stages: clean sequences, instrument dropout.
    let property_collator = FoundationCollator::new(
        model_config.peptide.clone(),
        FoundationCollatorConfig {
            retention_time_objective: rt_objective,
            corruption: training.corruption.instrument_only(),
        },
    )?;
    let optimizer_config = FoundationAdamWConfig {
        learning_rate: training.learning_rate,
        ..FoundationAdamWConfig::default()
    };
    let mut joint_optimizer = match training.strategy {
        FoundationTrainingStrategy::Joint => {
            Some(FoundationAdamW::new(model.varmap(), optimizer_config)?)
        }
        FoundationTrainingStrategy::ResearchCurriculum => None,
    };
    let mut peptide_optimizer =
        match training.strategy {
            FoundationTrainingStrategy::ResearchCurriculum => Some(
                FoundationAdamW::new_for_prefixes(model.varmap(), optimizer_config, &["peptide."])?,
            ),
            FoundationTrainingStrategy::Joint => None,
        };
    let mut inverse_optimizer = match training.strategy {
        FoundationTrainingStrategy::ResearchCurriculum => Some(FoundationAdamW::new_for_prefixes(
            model.varmap(),
            optimizer_config,
            &["inverse.", "alignment."],
        )?),
        FoundationTrainingStrategy::Joint => None,
    };
    // Execution planning counts only records the encoder can featurize: the live epoch order
    // has `live_train_indices.len()` entries, so cycles, exposure reporting, the LR schedule and
    // resume replay must not expect batches that filtering removed.
    let train_batches_per_epoch = match training.strategy {
        FoundationTrainingStrategy::Joint => live_train_indices.len().div_ceil(training.batch_size),
        FoundationTrainingStrategy::ResearchCurriculum => {
            research_curriculum_cycles(live_train_indices.len(), &training)
        }
    }
    .min(training.max_train_batches_per_epoch.unwrap_or(usize::MAX));
    if train_batches_per_epoch == 0 {
        anyhow::bail!(
            "TRAIN is too small for one research curriculum cycle with the configured property_batch_size"
        );
    }
    let updates_per_cycle = match training.strategy {
        FoundationTrainingStrategy::Joint => 1usize,
        FoundationTrainingStrategy::ResearchCurriculum => 5usize,
    };
    let planned_updates = training
        .epochs
        .saturating_mul(train_batches_per_epoch)
        .saturating_mul(updates_per_cycle)
        .max(1);
    let mut global_update = 0usize;
    // A byte per corpus record is cheaper than a set and reports exact across-epoch
    // coverage without materializing another copy of multi-million-record indices.
    let mut seen_property_records =
        if training.strategy == FoundationTrainingStrategy::ResearchCurriculum {
            vec![false; corpus.records.len()]
        } else {
            Vec::new()
        };

    fs::create_dir_all(output_dir)
        .with_context(|| format!("create foundation output {}", output_dir.display()))?;
    if let Some(consensus) = mobility_consensus.as_ref() {
        write_mobility_consensus_provenance(output_dir, consensus)?;
    }
    let mut resolved_training = training.clone();
    resolved_training.model = model_config.clone();
    fs::write(
        output_dir.join("training.yaml"),
        serde_yaml::to_string(&resolved_training)?,
    )
    .with_context(|| {
        format!(
            "write foundation training config to {}",
            output_dir.display()
        )
    })?;
    if let Some(alignment) = &ccs_alignment {
        fs::write(
            output_dir.join("ccs_source_alignment.tsv"),
            alignment.to_tsv(),
        )?;
    }
    let history = output_dir.join("training_history.tsv");
    let exposure_path = output_dir.join("training_exposure.tsv");
    if training.strategy == FoundationTrainingStrategy::ResearchCurriculum {
        fs::write(
            &exposure_path,
            "epoch\tcycles\tproperty_updates\tproperty_batch_size\tproperty_records\tnew_property_records\tcumulative_unique_property_records\ttrain_records\trt_labelled\tms2_labelled\tccs_labelled\tinverse_spectrum_records\n",
        )?;
    }
    let validation_metrics_path = output_dir.join("validation_metrics.tsv");
    fs::write(
        &history,
        "epoch\ttrain_total\ttrain_forward\ttrain_inverse\ttrain_inverse_ptm_mass\ttrain_peptide_contrastive\ttrain_cross_modal_alignment\tvalidation_total\tvalidation_forward\tvalidation_inverse\tvalidation_inverse_ptm_mass\tvalidation_peptide_contrastive\tvalidation_cross_modal_alignment\n",
    )?;
    let blind_validation_metrics_path = training
        .blind_validation
        .then(|| output_dir.join("validation_metrics_blind.tsv"));
    for path in std::iter::once(&validation_metrics_path).chain(&blind_validation_metrics_path) {
        fs::write(
        path,
        "epoch\trecords\trt_count\trt_mae_native\trt_rmse_native\tccs_count\tccs_mae\tccs_rmse\tms2_point_count\tms2_rmse\tms2_spectrum_count\tms2_cosine_similarity\tms2_spectral_angle\tms2_pearson\tinverse_sequence_count\tinverse_mean_nll\tinverse_teacher_forced_token_accuracy\tinverse_teacher_forced_sequence_exact_rate\tinverse_ptm_site_count\tinverse_ptm_mass_rmse_da\tretrieval_queries\tretrieval_top1_accuracy\tretrieval_mrr\tgeneration_attempts\tgeneration_success_rate\tgeneration_sequence_exact_rate\tgeneration_sequence_il_equivalent_rate\tgeneration_mean_length\tccs_bias\tccs_median_relative_error_pct\tccs_mean_relative_error_pct\tccs_median_relative_error_pct_z2\tccs_median_relative_error_pct_z3\tccs_median_relative_error_pct_z4plus\n",
    )?;
    }

    // `training.validate()` already rejected a bad telemetry config, so a failure here is
    // I/O (for example creating `telemetry/`). Telemetry is diagnostic only: warn and
    // train without it rather than abort after the output headers were written.
    let telemetry = training.telemetry.clone().and_then(|config| {
        FoundationTelemetryWriter::new(
            output_dir,
            config,
            &corpus.records,
            &validation_indices,
            training.batch_size,
            training.ms2_loss.cosine_epsilon,
        )
        .map_err(|error| {
            eprintln!("foundation_telemetry_warning disabled: {error:#}");
        })
        .ok()
    });

    let mut best_validation_loss = f64::INFINITY;
    let mut patience_reference_loss = f64::INFINITY;
    let mut best_forward_score = f64::INFINITY;
    let mut best_inverse_nll = f64::INFINITY;
    let mut epochs_without_improvement = 0usize;
    let mut completed_epochs = 0usize;

    // Resume: replay the skipped epochs' data order (pure function of seed ^ epoch) so the
    // exposure report and seen-record set match an uninterrupted run, and continue the LR
    // schedule at the exact update index. No training happens for these epochs.
    for epoch in 0..start_epoch {
        if training.strategy == FoundationTrainingStrategy::ResearchCurriculum {
            let order = epoch_order(
                &train_indices,
                sampler.as_ref(),
                &training,
                epoch,
                &fits_encoder,
            );
            write_research_exposure(
                &exposure_path,
                epoch + 1,
                &order,
                &corpus.records,
                &training,
                train_batches_per_epoch,
                train_indices.len(),
                &mut seen_property_records,
            )?;
        }
        global_update += train_batches_per_epoch * updates_per_cycle;
        completed_epochs = epoch + 1;
    }
    if start_epoch > 0 {
        eprintln!(
            "foundation_resume from_epoch={start_epoch} global_update={global_update} planned_updates={planned_updates} lr={:.9e} adam_moments=reset",
            scheduled_learning_rate(&training, global_update, planned_updates)
        );
    }

    for epoch in start_epoch..training.epochs {
        let order = epoch_order(
            &train_indices,
            sampler.as_ref(),
            &training,
            epoch,
            &fits_encoder,
        );
        let train_losses = match training.strategy {
            FoundationTrainingStrategy::Joint => run_epoch_joint(
                &model,
                &corpus.records,
                &order,
                &train_collator,
                &training,
                joint_optimizer.as_mut(),
                training.max_train_batches_per_epoch,
                epoch as u64,
                &mut global_update,
                planned_updates,
                &device,
                teacher.as_ref(),
            )?,
            FoundationTrainingStrategy::ResearchCurriculum => run_epoch_research_curriculum(
                &model,
                &corpus.records,
                &order,
                &train_collator,
                &property_collator,
                &training,
                mobility_consensus.as_ref(),
                peptide_optimizer
                    .as_mut()
                    .expect("research peptide optimizer"),
                inverse_optimizer
                    .as_mut()
                    .expect("research inverse optimizer"),
                training.max_train_batches_per_epoch,
                epoch as u64,
                &mut global_update,
                planned_updates,
                &device,
                teacher.as_ref(),
            )?,
        };
        if training.strategy == FoundationTrainingStrategy::ResearchCurriculum {
            write_research_exposure(
                &exposure_path,
                epoch + 1,
                &order,
                &corpus.records,
                &training,
                train_batches_per_epoch,
                train_indices.len(),
                &mut seen_property_records,
            )?;
        }
        let validation_losses = run_epoch_joint(
            &model,
            &corpus.records,
            &validation_indices,
            &train_collator,
            &training,
            None,
            training.max_validation_batches,
            training.seed ^ 0xa5a5_5a5a_1234_5678,
            &mut global_update,
            planned_updates,
            &device,
            teacher.as_ref(),
        )?;
        if !train_losses.total.is_finite() || !validation_losses.total.is_finite() {
            anyhow::bail!(
                "foundation training produced non-finite loss at epoch {}: train={} validation={}",
                epoch + 1,
                train_losses.total,
                validation_losses.total
            );
        }
        completed_epochs = epoch + 1;

        append_history(&history, completed_epochs, train_losses, validation_losses)?;
        let validation_metrics = evaluate_partition(
            &model,
            &corpus.records,
            &metric_indices,
            &ccs_floor_indices,
            training.batch_size,
            metric_max_batches,
            training.inverse_evaluation_records,
            training.generation_evaluation_records,
            training.ms2_loss.cosine_epsilon,
            false,
            &validation_indices,
            &device,
        )?;
        append_validation_metrics(
            &validation_metrics_path,
            completed_epochs,
            validation_metrics,
        )?;
        if let Some(path) = &blind_validation_metrics_path {
            let blind = evaluate_partition(
                &model,
                &corpus.records,
                &metric_indices,
                &ccs_floor_indices,
                training.batch_size,
                metric_max_batches,
                training.inverse_evaluation_records,
                training.generation_evaluation_records,
                training.ms2_loss.cosine_epsilon,
                true,
                &validation_indices,
                &device,
            )?;
            append_validation_metrics(path, completed_epochs, blind)?;
            eprintln!(
                "foundation_blind epoch={} rt_mae={} ccs_mae={} ccs_median_rel_pct={} ms2_cosine={} inverse_nll={} retrieval_mrr={}",
                completed_epochs,
                optional_metric(blind.rt_mae_native),
                optional_metric(blind.ccs_mae),
                optional_metric(blind.ccs_median_relative_error_pct),
                optional_metric(blind.ms2_cosine_similarity),
                optional_metric(blind.inverse_mean_nll),
                optional_metric(blind.retrieval_mrr),
            );
        }
        if let Some(writer) = telemetry
            .as_ref()
            .filter(|writer| writer.should_write(completed_epochs))
        {
            let context = TelemetryEpochContext {
                epoch: completed_epochs,
                global_update,
                learning_rate: scheduled_learning_rate(&training, global_update, planned_updates),
            };
            match writer.write_epoch(&model, &corpus.records, context, &device) {
                Ok(path) => eprintln!(
                    "foundation_telemetry epoch={completed_epochs} file={}",
                    path.display()
                ),
                Err(error) => eprintln!(
                    "foundation_telemetry_warning epoch={completed_epochs} error={error:#}"
                ),
            }
        }
        if training.save_epoch_checkpoints {
            let metadata = checkpoint_metadata(
                model_config.clone(),
                normalization,
                &corpus,
                &benchmark,
                completed_epochs,
                validation_losses.total,
            );
            model.save_checkpoint(
                output_dir.join(format!("epoch_{completed_epochs:03}")),
                &metadata,
            )?;
        }
        if let Some(score) = forward_balanced_score(validation_metrics) {
            if score < best_forward_score {
                best_forward_score = score;
                let metadata = checkpoint_metadata(
                    model_config.clone(),
                    normalization,
                    &corpus,
                    &benchmark,
                    completed_epochs,
                    validation_losses.total,
                );
                model.save_checkpoint(output_dir.join("best_forward"), &metadata)?;
            }
        }
        if let Some(inverse_nll) = validation_metrics.inverse_mean_nll {
            if inverse_nll < best_inverse_nll {
                best_inverse_nll = inverse_nll;
                let metadata = checkpoint_metadata(
                    model_config.clone(),
                    normalization,
                    &corpus,
                    &benchmark,
                    completed_epochs,
                    validation_losses.total,
                );
                model.save_checkpoint(output_dir.join("best_inverse"), &metadata)?;
            }
        }
        eprintln!(
            "foundation epoch={} train_loss={:.6} validation_loss={:.6} rt_mae={} ccs_mae={} ccs_median_rel_pct={} ms2_cosine={} inverse_nll={} inverse_tf_token_acc={} inverse_tf_seq_exact={} retrieval_mrr={} generation_exact={}",
            completed_epochs,
            train_losses.total,
            validation_losses.total,
            optional_metric(validation_metrics.rt_mae_native),
            optional_metric(validation_metrics.ccs_mae),
            optional_metric(validation_metrics.ccs_median_relative_error_pct),
            optional_metric(validation_metrics.ms2_cosine_similarity),
            optional_metric(validation_metrics.inverse_mean_nll),
            optional_metric(validation_metrics.inverse_teacher_forced_token_accuracy),
            optional_metric(validation_metrics.inverse_teacher_forced_sequence_exact_rate),
            optional_metric(validation_metrics.retrieval_mrr),
            optional_metric(validation_metrics.generation_sequence_exact_rate),
        );

        let step = early_stopping_step(
            validation_losses.total,
            training.early_stopping_min_delta,
            &mut best_validation_loss,
            &mut patience_reference_loss,
        );
        if step.significant {
            epochs_without_improvement = 0;
        } else if completed_epochs >= training.early_stopping_min_epochs {
            epochs_without_improvement += 1;
        }
        if step.new_best {
            let metadata = checkpoint_metadata(
                model_config.clone(),
                normalization,
                &corpus,
                &benchmark,
                completed_epochs,
                best_validation_loss,
            );
            model.save_checkpoint(output_dir, &metadata)?;
        }
        if !step.significant && epochs_without_improvement >= training.early_stopping_patience {
            break;
        }
    }

    Ok(FoundationTrainingSummary {
        completed_epochs,
        best_validation_loss,
        checkpoint: output_dir.to_path_buf(),
        validation_metrics: validation_metrics_path,
    })
}

struct EarlyStoppingStep {
    /// Strictly lower than every earlier loss: save the primary checkpoint.
    new_best: bool,
    /// Beat the patience reference by more than `min_delta`: reset patience.
    significant: bool,
}

/// Checkpoint selection tracks every strict improvement; patience uses a separate
/// reference that only moves on improvements larger than `min_delta`.
fn early_stopping_step(
    loss: f64,
    min_delta: f64,
    best_loss: &mut f64,
    patience_reference: &mut f64,
) -> EarlyStoppingStep {
    let new_best = loss < *best_loss;
    if new_best {
        *best_loss = loss;
    }
    let significant = loss + min_delta < *patience_reference;
    if significant {
        *patience_reference = loss;
    }
    EarlyStoppingStep {
        new_best,
        significant,
    }
}

fn checkpoint_metadata(
    model_config: FoundationModelConfig,
    normalization: FoundationTargetNormalizationConfig,
    corpus: &super::corpus::FoundationCorpus,
    benchmark: &FoundationBenchmarkManifest,
    completed_epochs: usize,
    validation_loss: f64,
) -> FoundationCheckpointMetadata {
    let mut metadata = FoundationCheckpointMetadata::new(
        model_config,
        normalization,
        corpus.instrument_names.clone(),
    );
    metadata.completed_epochs = completed_epochs;
    metadata.best_validation_loss = Some(validation_loss);
    metadata.corpus_fingerprint = Some(format!("fnv1a64:{:016x}", corpus.corpus_fingerprint));
    metadata.benchmark_fingerprint =
        Some(format!("fnv1a64:{:016x}", benchmark.manifest_fingerprint()));
    metadata
}

fn forward_balanced_score(metrics: FoundationEvaluationMetrics) -> Option<f64> {
    let rt = metrics.rt_mae_native? / 4.528375;
    let ccs = metrics.ccs_mae? / 8.80611929;
    let cosine = (1.0 - metrics.ms2_cosine_similarity?) / (1.0 - 0.904061);
    let spectral = (1.0 - metrics.ms2_spectral_angle?) / (1.0 - 0.747700);
    let pearson = (1.0 - metrics.ms2_pearson?) / (1.0 - 0.684548);
    Some(0.25 * rt + 0.40 * ccs + 0.12 * cosine + 0.12 * spectral + 0.11 * pearson)
}

fn run_epoch_joint(
    model: &FoundationModel,
    records: &[FoundationTrainingRecord],
    indices: &[usize],
    collator: &FoundationCollator,
    config: &FoundationTrainingConfig,
    mut optimizer: Option<&mut FoundationAdamW>,
    max_batches: Option<usize>,
    seed: u64,
    global_update: &mut usize,
    planned_updates: usize,
    device: &Device,
    teacher: Option<&FoundationModel>,
) -> Result<FoundationEpochLosses> {
    let mut aggregate = FoundationEpochLosses::default();
    for (batch_index, chunk) in indices
        .chunks(config.batch_size)
        .take(max_batches.unwrap_or(usize::MAX))
        .enumerate()
    {
        let owned = chunk
            .iter()
            .map(|&index| {
                records.get(index).cloned().ok_or_else(|| {
                    anyhow::anyhow!("foundation training record index {index} is out of bounds")
                })
            })
            .collect::<Result<Vec<_>>>()?;
        if owned.is_empty() {
            continue;
        }
        let batch_seed = seed ^ (batch_index as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let loss = batch_loss(
            model,
            &owned,
            collator,
            config,
            batch_seed,
            optimizer.is_some(),
            device,
            teacher,
        )?;
        if let Some(opt) = optimizer.as_mut() {
            let lr = scheduled_learning_rate(config, *global_update, planned_updates);
            (*opt).set_learning_rate(lr)?;
            (*opt).backward_step(&loss.total, config.max_gradient_norm)?;
            *global_update = (*global_update).saturating_add(1);
        }
        aggregate.add(loss.scalars);
    }
    if aggregate.batches == 0 {
        anyhow::bail!("foundation epoch produced no batches");
    }
    Ok(aggregate.means())
}

#[derive(Debug, Clone, Copy)]
enum FoundationCurriculumStage {
    Property,
    Representation,
    Mobility,
    Inverse,
}

/// Size the model's instrument vocabulary from the corpus. A structured acquisition-context corpus
/// fixes the vocabulary (one id per instrument context) and supplies its factorization.
fn apply_corpus_instrument_vocabulary(
    peptide: &mut super::config::FoundationConfig,
    corpus_config: &FoundationCorpusConfig,
    corpus: &super::corpus::FoundationCorpus,
) {
    match &corpus.instrument_context {
        Some(spec) => {
            peptide.instrument_vocab_size = spec.len();
            peptide.instrument_context = Some(spec.clone());
        }
        None => {
            peptide.instrument_vocab_size = corpus_config.instrument_vocab_size;
            peptide.instrument_context = None;
        }
    }
}

// The opt-in research schedule consumes two *different* property batches per
// cycle, as v0.51/v0.52 did. Missing config preserves the unified trainer's
// original same-batch schedule for existing experiments and small fixtures.
fn research_curriculum_cycles(records: usize, config: &FoundationTrainingConfig) -> usize {
    match config.property_batch_size {
        Some(size) => records / size.saturating_mul(2).max(1),
        None => records.div_ceil(config.batch_size),
    }
}

fn research_property_batches<'a>(
    indices: &'a [usize],
    cycle: usize,
    config: &FoundationTrainingConfig,
) -> (&'a [usize], &'a [usize]) {
    match config.property_batch_size {
        Some(size) => {
            let start = cycle * size * 2;
            (
                &indices[start..start + size],
                &indices[start + size..start + size * 2],
            )
        }
        None => {
            let start = cycle * config.batch_size;
            let batch = &indices[start..(start + config.batch_size).min(indices.len())];
            (batch, batch)
        }
    }
}

fn write_research_exposure(
    path: &Path,
    epoch: usize,
    indices: &[usize],
    records: &[FoundationTrainingRecord],
    config: &FoundationTrainingConfig,
    cycles: usize,
    train_records: usize,
    seen: &mut [bool],
) -> Result<()> {
    let mut selected = 0usize;
    let mut fresh = 0usize;
    let mut rt = 0usize;
    let mut ms2 = 0usize;
    let mut ccs = 0usize;
    let mut inverse = 0usize;
    for cycle in 0..cycles {
        let (a, b) = research_property_batches(indices, cycle, config);
        for &index in a.iter().chain(b.iter()) {
            let record = &records[index];
            selected += 1;
            if !seen[index] {
                seen[index] = true;
                fresh += 1;
            }
            if record.retention_time.normalized.is_some_and(f32::is_finite)
                || record.retention_time.harmonized.is_some_and(f32::is_finite)
                || record
                    .retention_time
                    .observed_seconds
                    .is_some_and(f32::is_finite)
            {
                rt += 1;
            }
            if !record.fragments.is_empty() {
                ms2 += 1;
            }
            if record.ccs.is_some_and(f32::is_finite) {
                ccs += 1;
            }
        }
        // Inverse uses only the first `batch_size` rows of property batch B.
        for &index in b.iter().take(config.batch_size) {
            let record = &records[index];
            if !record.observed_spectrum_peaks.is_empty() || !record.fragments.is_empty() {
                inverse += 1;
            }
        }
    }
    let cumulative_unique = seen.iter().filter(|&&value| value).count();
    let property_batch_size = config.property_batch_size.unwrap_or(config.batch_size);
    let line = format!(
        "{epoch}\t{cycles}\t{}\t{property_batch_size}\t{selected}\t{fresh}\t{cumulative_unique}\t{}\t{rt}\t{ms2}\t{ccs}\t{inverse}\n",
        cycles * 2,
        train_records
    );
    OpenOptions::new()
        .append(true)
        .open(path)?
        .write_all(line.as_bytes())?;
    println!("foundation_train_exposure\t{}", line.trim_end());
    Ok(())
}

fn run_epoch_research_curriculum(
    model: &FoundationModel,
    records: &[FoundationTrainingRecord],
    indices: &[usize],
    collator: &FoundationCollator,
    property_collator: &FoundationCollator,
    config: &FoundationTrainingConfig,
    mobility_consensus: Option<&MobilityConsensusSupervision>,
    peptide_optimizer: &mut FoundationAdamW,
    inverse_optimizer: &mut FoundationAdamW,
    max_batches: Option<usize>,
    seed: u64,
    global_update: &mut usize,
    planned_updates: usize,
    device: &Device,
    teacher: Option<&FoundationModel>,
) -> Result<FoundationEpochLosses> {
    let mut aggregate = FoundationEpochLosses::default();
    let mut stage_loss_sums = [0.0f64; 5];
    // Log-only gradient diagnostics per stage: sum of pre-clip norms, max norm, clipped count.
    let mut stage_grad = [(0.0f64, 0.0f64, 0usize); 5];
    let cycles =
        research_curriculum_cycles(indices.len(), config).min(max_batches.unwrap_or(usize::MAX));
    let consensus_order = mobility_consensus.map(|supervision| {
        deterministic_example_order(
            &supervision.examples,
            cycles.saturating_mul(config.mobility_batch_size.unwrap_or(config.batch_size)),
            seed,
            config.seed,
        )
    });
    for batch_index in 0..cycles {
        let (first_indices, second_indices) =
            research_property_batches(indices, batch_index, config);
        let property_batches = [first_indices, second_indices]
            .map(|chunk| {
                chunk
                    .iter()
                    .map(|&index| {
                        records.get(index).cloned().ok_or_else(|| {
                            anyhow::anyhow!(
                                "foundation training record index {index} is out of bounds"
                            )
                        })
                    })
                    .collect::<Result<Vec<_>>>()
            })
            .into_iter()
            .collect::<Result<Vec<_>>>()?;
        let cycle_seed = seed ^ (batch_index as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        for (stage_index, stage) in [
            FoundationCurriculumStage::Property,
            FoundationCurriculumStage::Property,
            FoundationCurriculumStage::Representation,
            FoundationCurriculumStage::Mobility,
            FoundationCurriculumStage::Inverse,
        ]
        .into_iter()
        .enumerate()
        {
            let stage_seed = cycle_seed ^ (stage_index as u64).wrapping_mul(0xd1b5_4a32_d192_ed03);
            let staged = staged_training_config(config, stage);
            let stage_collator = match stage {
                FoundationCurriculumStage::Representation => collator,
                _ => property_collator,
            };
            let loss = if matches!(stage, FoundationCurriculumStage::Mobility)
                && mobility_consensus.is_some()
            {
                let supervision = mobility_consensus.expect("checked presence");
                let order = consensus_order.as_ref().expect("consensus order exists");
                let mobility_batch = config.mobility_batch_size.unwrap_or(config.batch_size);
                let start = batch_index.saturating_mul(mobility_batch);
                let end = (start + mobility_batch).min(order.len());
                let examples = order[start..end]
                    .iter()
                    .map(|&index| supervision.examples[index].clone())
                    .collect::<Vec<_>>();
                mobility_consensus_batch_loss(
                    model,
                    records,
                    &examples,
                    staged.forward_loss_weights.ccs,
                    staged.conformation_proxy_weight,
                    stage_seed,
                    device,
                )?
            } else {
                let selected = match stage {
                    FoundationCurriculumStage::Property => &property_batches[stage_index],
                    FoundationCurriculumStage::Representation => &property_batches[0],
                    FoundationCurriculumStage::Inverse => &property_batches[1],
                    FoundationCurriculumStage::Mobility => &property_batches[0],
                };
                // Historical v0.52 used distinct property batches but smaller
                // representation batches; use a bounded inverse subset as well.
                let selected = if matches!(stage, FoundationCurriculumStage::Property) {
                    selected.as_slice()
                } else {
                    &selected[..selected.len().min(config.batch_size)]
                };
                batch_loss(
                    model,
                    selected,
                    stage_collator,
                    &staged,
                    stage_seed,
                    true,
                    device,
                    teacher,
                )?
            };
            let lr = scheduled_learning_rate(config, *global_update, planned_updates);
            if config
                .term_gradient_probe_every
                .is_some_and(|every| batch_index % every == 0)
                && loss.terms.len() > 1
            {
                let opt: &FoundationAdamW = match stage {
                    FoundationCurriculumStage::Inverse => inverse_optimizer,
                    _ => peptide_optimizer,
                };
                probe_term_gradients(opt, &loss, stage_index, batch_index, *global_update)?;
            }
            let step = match stage {
                FoundationCurriculumStage::Inverse => {
                    inverse_optimizer.set_learning_rate(lr)?;
                    inverse_optimizer.backward_step(&loss.total, config.max_gradient_norm)?
                }
                _ => {
                    peptide_optimizer.set_learning_rate(lr)?;
                    peptide_optimizer.backward_step(&loss.total, config.max_gradient_norm)?
                }
            };
            *global_update = (*global_update).saturating_add(1);
            let grad = &mut stage_grad[stage_index];
            grad.0 += step.gradient_norm;
            grad.1 = grad.1.max(step.gradient_norm);
            grad.2 += usize::from(step.gradient_scale < 1.0);
            stage_loss_sums[stage_index] += f64::from(loss.scalars.total);
            aggregate.add(loss.scalars);
        }
    }
    if aggregate.batches == 0 {
        anyhow::bail!("foundation research-curriculum epoch produced no updates");
    }
    let n = cycles as f64;
    println!(
        "foundation_stage_losses\tproperty_a={:.6}\tproperty_b={:.6}\trepresentation={:.6}\tmobility={:.6}\tinverse={:.6}",
        stage_loss_sums[0] / n,
        stage_loss_sums[1] / n,
        stage_loss_sums[2] / n,
        stage_loss_sums[3] / n,
        stage_loss_sums[4] / n
    );
    let mut line = String::from("foundation_stage_gradients");
    for (name, (sum, max, clipped)) in [
        "property_a",
        "property_b",
        "representation",
        "mobility",
        "inverse",
    ]
    .iter()
    .zip(stage_grad)
    {
        line.push_str(&format!(
            "\t{name}_mean_norm={:.6}\t{name}_max_norm={max:.6}\t{name}_clip_fraction={:.6}",
            sum / n,
            clipped as f64 / n
        ));
    }
    println!("{line}");
    Ok(aggregate.means())
}

/// Opt-in diagnostic. One extra backward pass per weighted loss term; parameters and
/// optimizer state are not changed. The norms are over the stage optimizer's variables,
/// before clipping. The cosine is with the gradient of the stage total.
fn probe_term_gradients(
    optimizer: &FoundationAdamW,
    loss: &BatchLoss,
    stage_index: usize,
    cycle: usize,
    update: usize,
) -> Result<()> {
    let total = loss.total.backward()?;
    let total_norm = optimizer.gradient_norm(&total)?;
    let total_value = loss.total.to_scalar::<f32>()?;
    let mut term_sum = 0.0f32;
    for (_, term) in &loss.terms {
        term_sum += term.to_scalar::<f32>()?;
    }
    // Must be about 0; otherwise the term list misses part of the stage loss.
    let sum_residual = total_value - term_sum;
    let mut line = format!(
        "foundation_term_gradients\tstage={stage_index}\tcycle={cycle}\tupdate={update}\ttotal_value={total_value:.6}\tsum_residual={sum_residual:.3e}\ttotal_norm={total_norm:.6}"
    );
    for (name, term) in &loss.terms {
        let grads = term.backward()?;
        let norm = optimizer.gradient_norm(&grads)?;
        let cosine = optimizer
            .gradient_cosine(&grads, &total)?
            .map_or_else(|| "NA".to_string(), |c| format!("{c:.6}"));
        line.push_str(&format!(
            "\t{name}_value={:.6}\t{name}_norm={norm:.6}\t{name}_cos_total={cosine}",
            term.to_scalar::<f32>()?
        ));
    }
    println!("{line}");
    Ok(())
}

fn mobility_consensus_batch_loss(
    model: &FoundationModel,
    records: &[FoundationTrainingRecord],
    examples: &[MobilityConsensusExample],
    ccs_weight: f64,
    conformation_proxy_weight: f64,
    seed: u64,
    device: &Device,
) -> Result<BatchLoss> {
    if examples.is_empty() {
        anyhow::bail!("mobility consensus batch has no examples");
    }
    let mut owned = Vec::with_capacity(examples.len());
    let mut ccs_values = Vec::with_capacity(examples.len());
    let mut weights = Vec::with_capacity(examples.len());
    for example in examples {
        let record = records
            .get(example.representative_index)
            .ok_or_else(|| anyhow::anyhow!("consensus representative outside corpus"))?;
        let charge = record
            .context
            .charge
            .ok_or_else(|| anyhow::anyhow!("consensus representative missing charge"))?;
        let mz = record
            .context
            .precursor_mz
            .ok_or_else(|| anyhow::anyhow!("consensus representative missing precursor m/z"))?;
        let factor = bruker_ccs_factor_from_values(charge, mz)
            .ok_or_else(|| anyhow::anyhow!("invalid Bruker CCS conversion physics"))?;
        let ccs = f64::from(example.target_mobility) * factor;
        if !ccs.is_finite() || ccs <= 0.0 || !example.weight.is_finite() || example.weight <= 0.0 {
            anyhow::bail!("invalid mobility consensus target/weight");
        }
        ccs_values.push(ccs as f32);
        weights.push(example.weight);
        owned.push(record.clone());
    }
    let input = model.peptide_collator().collate(&owned, device, seed)?;
    let (output, auxiliaries) =
        model.forward_properties_with_auxiliaries_t(&input.input, &input.context, true)?;
    // The production specialist currently predicts standardized CCS, not native mobility.
    // Convert source-aware mobility consensus to native CCS *before* TRAIN-fitted
    // CCS standardization. This preserves a physically meaningful supervision target.
    let native_ccs = Tensor::from_vec(ccs_values, (examples.len(), 1), device)?;
    let target = model
        .target_normalization()
        .ccs
        .normalize_tensor(&native_ccs)?;
    let weight = Tensor::from_vec(weights, (examples.len(), 1), device)?;
    let delta = (&output.ccs - &target)?;
    let weight_sum = weight.sum_all()?.clamp(1.0e-6, f64::INFINITY)?;
    let mse = delta
        .sqr()?
        .broadcast_mul(&weight)?
        .sum_all()?
        .broadcast_div(&weight_sum)?;
    // Historical-style normalized pseudo-Huber alongside a lower-weight MSE.
    let robust = delta
        .affine(2.0, 0.0)?
        .sqr()?
        .affine(1.0, 1.0)?
        .sqrt()?
        .affine(0.25, -0.25)?;
    let pseudo_huber = robust
        .broadcast_mul(&weight)?
        .sum_all()?
        .broadcast_div(&weight_sum)?;
    let mut combined = (pseudo_huber + mse.affine(0.25, 0.0)?)?.affine(ccs_weight, 0.0)?;
    let mut terms = vec![("ccs", combined.clone())];
    if conformation_proxy_weight > 0.0 {
        let proxy = auxiliaries
            .as_ref()
            .and_then(|aux| aux.conformation_proxy.as_ref())
            .ok_or_else(|| {
                anyhow::anyhow!("conformation auxiliary requested without enabled mobility head")
            })?;
        let target = conformation_proxy_targets_v0520(
            &owned,
            model.config().peptide.max_sequence_len,
            device,
        )?;
        let mask = Tensor::ones(target.dims().to_vec(), candle_core::DType::F32, device)?;
        let loss = masked_mse(proxy, &target, &mask)?;
        let weighted = loss.affine(conformation_proxy_weight, 0.0)?;
        terms.push(("conformation", weighted.clone()));
        combined = (combined + weighted)?;
    }
    let scalar = combined.to_scalar::<f32>()?;
    Ok(BatchLoss {
        total: combined,
        scalars: BatchLossScalars {
            total: scalar,
            forward: scalar,
            ..BatchLossScalars::default()
        },
        terms,
    })
}

fn write_mobility_consensus_provenance(
    output_dir: &Path,
    supervision: &MobilityConsensusSupervision,
) -> Result<()> {
    let mut detail = String::from(
        "source\traw_records\tshared_identities\taffine_intercept\taffine_slope\tresidual_mae\treliability\n",
    );
    for (source, entry) in &supervision.source_supervision {
        use std::fmt::Write as _;
        let (intercept, slope) = entry.affine_parameters();
        writeln!(
            &mut detail,
            "{}\t{}\t{}\t{:.8}\t{:.8}\t{:.8}\t{:.8}",
            source,
            entry.raw_records,
            entry.shared_identities,
            intercept,
            slope,
            entry.residual_mae,
            entry.reliability
        )?;
    }
    fs::write(output_dir.join("mobility_source_reliability.tsv"), detail)?;
    fs::write(
        output_dir.join("mobility_consensus_summary.tsv"),
        format!(
            "metric\tvalue\ntrain_valid_mobility_records\t{}\ntrain_consensus_examples\t{}\nmultisource_examples\t{}\nsingleton_examples\t{}\nmean_weight\t{:.8}\nmean_adjusted_delta\t{:.8}\nfingerprint\tfnv1a64:{:016x}\ndropped_examples\t{}\n",
            supervision.raw_records,
            supervision.examples.len(),
            supervision.multisource_examples,
            supervision.singleton_examples,
            supervision.mean_weight,
            supervision.mean_abs_adjusted_delta_to_consensus,
            supervision.fingerprint,
            supervision.dropped_examples,
        ),
    )?;
    Ok(())
}

fn staged_training_config(
    base: &FoundationTrainingConfig,
    stage: FoundationCurriculumStage,
) -> FoundationTrainingConfig {
    let mut config = base.clone();
    config.forward_loss_weights = FoundationLossWeights {
        rt: 0.0,
        ccs: 0.0,
        ms2: 0.0,
        masked_residue: 0.0,
        chemistry: 0.0,
        contrastive: 0.0,
    };
    config.peptide_contrastive_weight = 0.0;
    config.inverse_weight = 0.0;
    config.inverse_ptm_mass_weight = 0.0;
    config.cross_modal_alignment_weight = 0.0;
    config.pair_auxiliary_weight = 0.0;
    config.chemistry_summary_weight = 0.0;
    config.conformation_proxy_weight = 0.0;
    match stage {
        FoundationCurriculumStage::Property => {
            config.forward_loss_weights.rt = base.forward_loss_weights.rt;
            config.forward_loss_weights.ms2 = base.forward_loss_weights.ms2;
            config.pair_auxiliary_weight = base.pair_auxiliary_weight;
            config.chemistry_summary_weight = base.chemistry_summary_weight;
        }
        FoundationCurriculumStage::Representation => {
            config.forward_loss_weights.masked_residue =
                base.forward_loss_weights.masked_residue.max(0.15);
            config.forward_loss_weights.chemistry = base.forward_loss_weights.chemistry.max(0.10);
            config.peptide_contrastive_weight = base.peptide_contrastive_weight.max(0.05);
            config.pair_auxiliary_weight = base.pair_auxiliary_weight;
            config.chemistry_summary_weight = base.chemistry_summary_weight;
        }
        FoundationCurriculumStage::Mobility => {
            config.forward_loss_weights.ccs = base.forward_loss_weights.ccs;
            config.conformation_proxy_weight = base.conformation_proxy_weight;
        }
        FoundationCurriculumStage::Inverse => {
            config.inverse_weight = base.inverse_weight;
            config.inverse_ptm_mass_weight = base.inverse_ptm_mass_weight;
            config.cross_modal_alignment_weight = base.cross_modal_alignment_weight;
        }
    }
    config
}

fn scheduled_learning_rate(
    config: &FoundationTrainingConfig,
    update: usize,
    planned_updates: usize,
) -> f64 {
    if config.strategy == FoundationTrainingStrategy::Joint
        && config.warmup_steps == 0
        && (config.min_learning_rate_ratio - 1.0).abs() <= f64::EPSILON
    {
        return config.learning_rate;
    }
    if config.warmup_steps > 0 && update < config.warmup_steps {
        return config.learning_rate * ((update + 1) as f64 / config.warmup_steps as f64);
    }
    let decay_start = config.warmup_steps.min(planned_updates);
    let decay_steps = planned_updates.saturating_sub(decay_start).max(1);
    let progress = update.saturating_sub(decay_start).min(decay_steps) as f64 / decay_steps as f64;
    let cosine = 0.5 * (1.0 + (std::f64::consts::PI * progress).cos());
    let ratio = config.min_learning_rate_ratio + (1.0 - config.min_learning_rate_ratio) * cosine;
    config.learning_rate * ratio
}

/// Relational knowledge-distillation loss on residue embeddings.
///
/// Matches the student's row-normalized residue self-similarity (Gram) matrix to the teacher's.
/// Because the comparison is in the `[L, L]` similarity space, it is independent of the embedding
/// width, so a narrow student (e.g. model_dim 160) can be matched to the 320-wide teacher with no
/// projection parameters. Padded residues are masked out on both axes.
fn residue_relational_distillation(
    student: &Tensor,
    teacher: &Tensor,
    residue_mask: &Tensor,
) -> candle_core::Result<Tensor> {
    // student/teacher: [B, L, D_s] / [B, L, D_t]; residue_mask: [B, L].
    let (batch, length, _) = student.dims3()?;
    let (teacher_batch, teacher_length, _) = teacher.dims3()?;
    let (mask_batch, mask_length) = residue_mask.dims2()?;
    if (batch, length) != (teacher_batch, teacher_length)
        || (batch, length) != (mask_batch, mask_length)
    {
        candle_core::bail!(
            "relational distillation shape mismatch: student [{batch}, {length}, _], teacher [{teacher_batch}, {teacher_length}, _], mask [{mask_batch}, {mask_length}]"
        );
    }
    // eps inside the sqrt keeps the gradient finite for all-zero (e.g. padded) rows.
    let normalize = |e: &Tensor| -> candle_core::Result<Tensor> {
        let norm = (e.sqr()?.sum_keepdim(2)? + 1e-12)?.sqrt()?; // [B, L, 1]
        e.broadcast_div(&norm)
    };
    let sn = normalize(student)?;
    let tn = normalize(&teacher.detach())?;
    let gs = sn.matmul(&sn.transpose(1, 2)?.contiguous()?)?; // [B, L, L]
    let gt = tn.matmul(&tn.transpose(1, 2)?.contiguous()?)?;
    let diff = (gs - gt)?.sqr()?; // [B, L, L]
    // Pairwise mask m_i * m_j over valid residues.
    let m = residue_mask.to_dtype(diff.dtype())?; // [B, L]
    let pair_mask = m.unsqueeze(2)?.broadcast_mul(&m.unsqueeze(1)?)?; // [B, L, L]
    let masked = (diff * &pair_mask)?;
    // Tensor-side denominator: no host sync, and an all-padding batch yields 0, not NaN.
    let denom = pair_mask.sum_all()?.clamp(1.0, f64::INFINITY)?;
    masked.sum_all()?.div(&denom)
}

fn batch_loss(
    model: &FoundationModel,
    records: &[FoundationTrainingRecord],
    collator: &FoundationCollator,
    config: &FoundationTrainingConfig,
    seed: u64,
    train: bool,
    device: &Device,
    teacher: Option<&FoundationModel>,
) -> Result<BatchLoss> {
    let views = collator.collate_views(records, device, seed)?;
    let use_auxiliary = train
        && (config.pair_auxiliary_weight > 0.0
            || config.chemistry_summary_weight > 0.0
            || config.conformation_proxy_weight > 0.0);
    let (first, auxiliaries) = if use_auxiliary {
        model.forward_properties_with_auxiliaries_t(
            &views.first.input,
            &views.first.context,
            train,
        )?
    } else {
        (
            model.forward_properties_t(&views.first.input, &views.first.context, train)?,
            None,
        )
    };
    let targets = normalized_targets(&views.first.targets, model.target_normalization())?;
    let d = config.distillation;
    let forward_distillation = d.rt_weight > 0.0 || d.ccs_weight > 0.0 || d.ms2_weight > 0.0;
    let embedding_distillation = d.embedding_weight > 0.0;
    // Skip the forward teacher pass entirely when no forward/embedding term is weighted.
    let forward_teacher = teacher.filter(|_| forward_distillation || embedding_distillation);
    let mut teacher_residue_embeddings: Option<Tensor> = None;
    let teacher_outputs = if let Some(teacher) = forward_teacher {
        let output =
            teacher.forward_properties_t(&views.first.input, &views.first.context, false)?;
        if embedding_distillation {
            teacher_residue_embeddings = Some(output.foundation.residue_embeddings.detach());
        }
        FoundationTeacherOutputs {
            rt: forward_distillation.then(|| output.rt.detach()),
            ccs: forward_distillation.then(|| output.ccs.detach()),
            ms2: forward_distillation.then(|| output.ms2.detach()),
            inverse_token_logits: None,
        }
    } else {
        FoundationTeacherOutputs::default()
    };
    let distilled = multi_task_loss_with_distillation(
        &first,
        &targets,
        &teacher_outputs,
        config.forward_loss_weights,
        config.ms2_loss,
        config.distillation,
    )?;
    let forward = distilled.native.clone();
    let mut total = forward.total.clone();
    // Weighted terms in the same order they are summed. Forward terms use the configured
    // task weights, exactly as in multi_task_loss_with_ms2_config.
    let mut terms: Vec<(&'static str, Tensor)> = Vec::new();
    if forward_teacher.is_some() && forward_distillation {
        let weighted = (distilled.total - &forward.total)?;
        terms.push(("distillation", weighted.clone()));
        total = (total + weighted)?;
    }
    // Relational (RKD) residue-embedding distillation: match the teacher's row-normalized
    // residue self-similarity. Width-agnostic, so a narrower student can be matched to the
    // 320-wide teacher without any projection parameters.
    if embedding_distillation {
        if let Some(teacher_emb) = teacher_residue_embeddings.as_ref() {
            let rkd = residue_relational_distillation(
                &first.foundation.residue_embeddings,
                teacher_emb,
                &views.first.input.residue_mask,
            )?;
            let weighted = rkd.affine(d.embedding_weight, 0.0)?;
            terms.push(("embedding", weighted.clone()));
            total = (total + weighted)?;
        }
    }
    // Weighted terms in the same order they are summed. Forward terms use the configured
    // task weights, exactly as in multi_task_loss_with_ms2_config.
    let w = config.forward_loss_weights;
    for (name, value, weight) in [
        ("rt", &forward.rt, w.rt),
        ("ccs", &forward.ccs, w.ccs),
        ("ms2", &forward.ms2, w.ms2),
        ("masked_residue", &forward.masked_residue, w.masked_residue),
        ("chemistry", &forward.chemistry, w.chemistry),
    ] {
        if let Some(value) = value {
            if weight != 0.0 {
                terms.push((name, value.affine(weight, 0.0)?));
            }
        }
    }
    if use_auxiliary {
        let aux = auxiliaries.as_ref().ok_or_else(|| {
            anyhow::anyhow!("auxiliary losses configured but auxiliary model heads are disabled")
        })?;
        let sequence_len = aux.pair_logits.dims4()?.1;
        if config.pair_auxiliary_weight > 0.0 {
            let (target, mask) = pair_interaction_targets(records, sequence_len, device)?;
            let loss = masked_bce_with_logits(&aux.pair_logits, &target, &mask)?;
            let weighted = loss.affine(config.pair_auxiliary_weight, 0.0)?;
            terms.push(("pair_aux", weighted.clone()));
            total = (total + weighted)?;
        }
        if config.chemistry_summary_weight > 0.0 {
            let target = chemistry_summary_targets(records, sequence_len, device)?;
            let mask = Tensor::ones(target.dims().to_vec(), candle_core::DType::F32, device)?;
            let loss = masked_mse(&aux.chemistry_summary, &target, &mask)?;
            let weighted = loss.affine(config.chemistry_summary_weight, 0.0)?;
            terms.push(("chem_summary", weighted.clone()));
            total = (total + weighted)?;
        }
        if config.conformation_proxy_weight > 0.0 {
            let prediction = aux.conformation_proxy.as_ref().ok_or_else(|| {
                anyhow::anyhow!(
                    "conformation auxiliary enabled without the native mobility specialist"
                )
            })?;
            let target = conformation_proxy_targets_v0520(records, sequence_len, device)?;
            let mask = Tensor::ones(target.dims().to_vec(), candle_core::DType::F32, device)?;
            let loss = masked_mse(prediction, &target, &mask)?;
            let weighted = loss.affine(config.conformation_proxy_weight, 0.0)?;
            terms.push(("conformation", weighted.clone()));
            total = (total + weighted)?;
        }
    }

    let peptide_contrastive = if records.len() > 1 && config.peptide_contrastive_weight > 0.0 {
        let second =
            model.forward_properties_t(&views.second.input, &views.second.context, train)?;
        let loss = contrastive_info_nce_loss(
            &first.contrastive_projection,
            &second.contrastive_projection,
            config.contrastive_temperature,
        )?;
        let weighted = loss.affine(config.peptide_contrastive_weight, 0.0)?;
        terms.push(("contrastive", weighted.clone()));
        total = (total + weighted)?;
        Some(loss)
    } else {
        None
    };

    let inverse_records = records
        .iter()
        .filter(|record| FoundationSpectrum::from_training_record(record).is_some())
        .cloned()
        .collect::<Vec<_>>();

    let mut inverse_loss = None;
    let mut inverse_ptm_mass_loss = None;
    let mut cross_modal_alignment = None;
    // Native inverse loss and inverse distillation are gated independently.
    let native_inverse = config.inverse_weight > 0.0;
    let inverse_teacher = teacher.filter(|_| config.distillation.inverse_token_weight > 0.0);
    if !inverse_records.is_empty() && (native_inverse || inverse_teacher.is_some()) {
        let spectra = inverse_records
            .iter()
            .map(|record| FoundationSpectrum::from_training_record(record).unwrap())
            .collect::<Vec<_>>();
        let spectrum_batch = model.spectrum_collator().collate(&spectra, device)?;
        let peptides = inverse_records
            .iter()
            .map(|record| record.peptidoform.clone())
            .collect::<Vec<_>>();
        let causal_batch = model.causal_collator().collate(&peptides, device)?;
        let clean = model
            .peptide_collator()
            .collate(&inverse_records, device, 0)?;
        let inverse_output =
            model.inverse_forward_t(&causal_batch, &spectrum_batch, &clean.context, train)?;
        if native_inverse {
            // Scheduled sampling: feed the decoder its own residue predictions at a
            // fraction of prefix positions so free generation learns to recover
            // from its errors instead of collapsing (train only; eval stays
            // teacher-forced for comparable metrics).
            let token_logits_source = if train
                && config.inverse_scheduled_sampling_probability > 0.0
            {
                model.inverse_scheduled_sampling_forward(
                    &causal_batch,
                    &spectrum_batch,
                    &clean.context,
                    &inverse_output,
                    config.inverse_scheduled_sampling_probability,
                    seed,
                )?
            } else {
                inverse_output.clone()
            };
            let token_loss = super::causal::foundation_causal_next_token_loss(
                &token_logits_source,
                &causal_batch,
            )?;
            let weighted = token_loss.affine(config.inverse_weight, 0.0)?;
            terms.push(("inverse", weighted.clone()));
            total = (total + weighted)?;
            inverse_loss = Some(token_loss);
        }

        if let Some(teacher) = inverse_teacher {
            let teacher_spectrum_batch = teacher.spectrum_collator().collate(&spectra, device)?;
            let teacher_causal_batch = teacher.causal_collator().collate(&peptides, device)?;
            let teacher_clean = teacher
                .peptide_collator()
                .collate(&inverse_records, device, 0)?;
            let teacher_output = teacher.inverse_forward_t(
                &teacher_causal_batch,
                &teacher_spectrum_batch,
                &teacher_clean.context,
                false,
            )?;
            let distillation = inverse_token_distillation_loss(
                &inverse_output.token_logits,
                Some(&teacher_output.token_logits.detach()),
                &causal_batch.active_indices,
            )?
            .context("inverse token distillation produced no loss")?;
            let weighted = distillation.affine(config.distillation.inverse_token_weight, 0.0)?;
            terms.push(("inverse_distillation", weighted.clone()));
            total = (total + weighted)?;
        }

        // Auxiliary inverse objectives keep their historical dependence on the native
        // inverse loss being enabled.
        if native_inverse && config.inverse_ptm_mass_weight > 0.0 {
            let mass_loss = model.inverse_mass_loss(&inverse_output, &causal_batch)?;
            let weighted = mass_loss.affine(config.inverse_ptm_mass_weight, 0.0)?;
            terms.push(("inverse_ptm_mass", weighted.clone()));
            total = (total + weighted)?;
            inverse_ptm_mass_loss = Some(mass_loss);
        }

        if native_inverse && inverse_records.len() > 1 && config.cross_modal_alignment_weight > 0.0
        {
            let peptide_output = model.forward_properties_t(&clean.input, &clean.context, train)?;
            let spectrum_projection = model.project_spectrum(&inverse_output.spectrum_embedding)?;
            let alignment = contrastive_info_nce_loss(
                &peptide_output.contrastive_projection,
                &spectrum_projection,
                config.contrastive_temperature,
            )?;
            let weighted = alignment.affine(config.cross_modal_alignment_weight, 0.0)?;
            terms.push(("alignment", weighted.clone()));
            total = (total + weighted)?;
            cross_modal_alignment = Some(alignment);
        }
    }

    let scalars = BatchLossScalars {
        total: total.to_scalar::<f32>()?,
        forward: forward.total.to_scalar::<f32>()?,
        inverse: optional_scalar(inverse_loss.as_ref())?,
        inverse_ptm_mass: optional_scalar(inverse_ptm_mass_loss.as_ref())?,
        peptide_contrastive: optional_scalar(peptide_contrastive.as_ref())?,
        cross_modal_alignment: optional_scalar(cross_modal_alignment.as_ref())?,
    };
    Ok(BatchLoss {
        total,
        scalars,
        terms,
    })
}

fn normalized_targets(
    targets: &FoundationTargets,
    normalization: FoundationTargetNormalizationConfig,
) -> Result<FoundationTargets> {
    let mut normalized = targets.clone();
    normalized.rt = targets
        .rt
        .as_ref()
        .map(|value| normalization.rt.normalize_tensor(value))
        .transpose()?;
    normalized.ccs = targets
        .ccs
        .as_ref()
        .map(|value| normalization.ccs.normalize_tensor(value))
        .transpose()?;
    Ok(normalized)
}

fn optional_scalar(value: Option<&Tensor>) -> Result<Option<f32>> {
    Ok(value.map(|tensor| tensor.to_scalar::<f32>()).transpose()?)
}

fn partition_indices(
    benchmark: &FoundationBenchmarkManifest,
    partition: FoundationPartition,
) -> Vec<usize> {
    benchmark
        .entries
        .iter()
        .filter(|entry| entry.partition == partition)
        .map(|entry| entry.record_index)
        .collect()
}

/// TRAIN order for one epoch: the historical seeded shuffle with records the encoder cannot
/// featurize removed (`keep`), and the consumed prefix replaced by balanced draws when
/// `epoch_sampling` is configured. A pure function of (seed, epoch), so resume replay
/// reproduces it.
fn epoch_order(
    train_indices: &[usize],
    sampler: Option<&FoundationEpochSampler>,
    training: &FoundationTrainingConfig,
    epoch: usize,
    keep: &dyn Fn(usize) -> bool,
) -> Vec<usize> {
    let mut order = train_indices.to_vec();
    shuffle_indices(&mut order, training.seed ^ epoch as u64);
    order.retain(|&index| keep(index));
    if let Some(sampler) = sampler {
        let needed = epoch_records_consumed(order.len(), training);
        sampler.fill(
            &mut order,
            needed,
            training.seed ^ (epoch as u64).wrapping_mul(0xa076_1d64_78bd_642f) ^ 0x5eed_ba1a,
        );
    }
    order
}

/// Number of leading TRAIN-order entries one epoch consumes.
fn epoch_records_consumed(records: usize, training: &FoundationTrainingConfig) -> usize {
    let max = training.max_train_batches_per_epoch.unwrap_or(usize::MAX);
    let consumed = match training.strategy {
        FoundationTrainingStrategy::ResearchCurriculum => {
            let per_cycle = training
                .property_batch_size
                .map_or(training.batch_size, |size| size * 2);
            research_curriculum_cycles(records, training)
                .min(max)
                .saturating_mul(per_cycle)
        }
        FoundationTrainingStrategy::Joint => max.saturating_mul(training.batch_size),
    };
    consumed.min(records)
}

fn shuffle_indices(values: &mut [usize], seed: u64) {
    if values.len() < 2 {
        return;
    }
    let mut state = seed.max(1);
    for index in (1..values.len()).rev() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let swap = (state as usize) % (index + 1);
        values.swap(index, swap);
    }
}

/// Median of the relative errors whose charge passes `keep`; `None` when there are none.
fn median_relative_error(errors: &[(i32, f64)], keep: impl Fn(i32) -> bool) -> Option<f64> {
    let mut values: Vec<f64> = errors
        .iter()
        .filter(|(z, _)| keep(*z))
        .map(|(_, e)| *e)
        .collect();
    if values.is_empty() {
        return None;
    }
    values.sort_by(f64::total_cmp);
    let mid = values.len() / 2;
    Some(match values.len() % 2 {
        1 => values[mid],
        _ => 0.5 * (values[mid - 1] + values[mid]),
    })
}

#[derive(Debug, Default)]
struct EvaluationAccumulator {
    records: usize,
    rt_abs_error_sum: f64,
    rt_squared_error_sum: f64,
    rt_count: usize,
    ccs_abs_error_sum: f64,
    ccs_squared_error_sum: f64,
    ccs_signed_error_sum: f64,
    ccs_count: usize,
    /// (precursor charge, relative error in percent) per scored CCS record.
    ccs_relative_errors: Vec<(i32, f64)>,
    ms2_squared_error_sum: f64,
    ms2_point_count: usize,
    ms2_cosine_sum: f64,
    ms2_spectral_angle_sum: f64,
    ms2_pearson_sum: f64,
    ms2_pearson_count: usize,
    ms2_spectrum_count: usize,
    inverse_nll_sum: f64,
    inverse_sequence_count: usize,
    inverse_tf_token_correct: usize,
    inverse_tf_token_total: usize,
    inverse_tf_sequence_exact: usize,
    inverse_tf_sequence_count: usize,
    inverse_ptm_scaled_squared_error_sum: f64,
    inverse_ptm_site_count: usize,
    retrieval_top1_count: usize,
    retrieval_reciprocal_rank_sum: f64,
    retrieval_queries: usize,
    generation_attempts: usize,
    generation_successes: usize,
    generation_exact: usize,
    generation_il_equivalent: usize,
    generation_length_sum: usize,
}

impl EvaluationAccumulator {
    fn finish(self) -> FoundationEvaluationMetrics {
        FoundationEvaluationMetrics {
            records: self.records,
            rt_count: self.rt_count,
            rt_mae_native: ratio(self.rt_abs_error_sum, self.rt_count),
            rt_rmse_native: ratio(self.rt_squared_error_sum, self.rt_count).map(f64::sqrt),
            ccs_count: self.ccs_count,
            ccs_mae: ratio(self.ccs_abs_error_sum, self.ccs_count),
            ccs_rmse: ratio(self.ccs_squared_error_sum, self.ccs_count).map(f64::sqrt),
            ccs_bias: ratio(self.ccs_signed_error_sum, self.ccs_count),
            ccs_median_relative_error_pct: median_relative_error(&self.ccs_relative_errors, |_| {
                true
            }),
            ccs_mean_relative_error_pct: ratio(
                self.ccs_relative_errors.iter().map(|(_, e)| e).sum(),
                self.ccs_relative_errors.len(),
            ),
            ccs_median_relative_error_pct_z2: median_relative_error(
                &self.ccs_relative_errors,
                |z| z == 2,
            ),
            ccs_median_relative_error_pct_z3: median_relative_error(
                &self.ccs_relative_errors,
                |z| z == 3,
            ),
            ccs_median_relative_error_pct_z4plus: median_relative_error(
                &self.ccs_relative_errors,
                |z| z >= 4,
            ),
            ms2_point_count: self.ms2_point_count,
            ms2_rmse: ratio(self.ms2_squared_error_sum, self.ms2_point_count).map(f64::sqrt),
            ms2_spectrum_count: self.ms2_spectrum_count,
            ms2_cosine_similarity: ratio(self.ms2_cosine_sum, self.ms2_spectrum_count),
            ms2_spectral_angle: ratio(self.ms2_spectral_angle_sum, self.ms2_spectrum_count),
            ms2_pearson: ratio(self.ms2_pearson_sum, self.ms2_pearson_count),
            inverse_sequence_count: self.inverse_sequence_count,
            inverse_mean_nll: ratio(self.inverse_nll_sum, self.inverse_sequence_count),
            inverse_teacher_forced_token_accuracy: ratio(
                self.inverse_tf_token_correct as f64,
                self.inverse_tf_token_total,
            ),
            inverse_teacher_forced_sequence_exact_rate: ratio(
                self.inverse_tf_sequence_exact as f64,
                self.inverse_tf_sequence_count,
            ),
            inverse_ptm_site_count: self.inverse_ptm_site_count,
            inverse_ptm_mass_rmse_da: ratio(
                self.inverse_ptm_scaled_squared_error_sum,
                self.inverse_ptm_site_count,
            )
            .map(|mse| mse.sqrt() * f64::from(FOUNDATION_OPEN_PTM_MASS_SCALE_DA)),
            retrieval_queries: self.retrieval_queries,
            retrieval_top1_accuracy: ratio(
                self.retrieval_top1_count as f64,
                self.retrieval_queries,
            ),
            retrieval_mrr: ratio(self.retrieval_reciprocal_rank_sum, self.retrieval_queries),
            generation_attempts: self.generation_attempts,
            generation_success_rate: ratio(
                self.generation_successes as f64,
                self.generation_attempts,
            ),
            generation_sequence_exact_rate: ratio(
                self.generation_exact as f64,
                self.generation_attempts,
            ),
            generation_sequence_il_equivalent_rate: ratio(
                self.generation_il_equivalent as f64,
                self.generation_attempts,
            ),
            generation_mean_length: ratio(
                self.generation_length_sum as f64,
                self.generation_successes,
            ),
        }
    }
}

/// Record indices of the corpus sources whose PRIDE accession is in `accessions`. Every listed
/// accession must match at least one source, so a typo cannot silently hold out nothing.
fn holdout_train_records(
    corpus: &FoundationCorpus,
    accessions: &[String],
) -> Result<std::collections::HashSet<usize>> {
    let wanted: std::collections::BTreeMap<String, usize> = accessions
        .iter()
        .map(|a| (a.trim().to_ascii_uppercase(), 0))
        .collect();
    let mut matched = wanted;
    let mut held_out = std::collections::HashSet::new();
    for source in &corpus.sources {
        let accession = pride_accession(&format!("{} {}", source.id, source.path.display()));
        if let Some(count) = accession.and_then(|a| matched.get_mut(&a)) {
            *count += source.record_count;
            held_out.extend(source.record_start..source.record_start + source.record_count);
        }
    }
    if let Some((missing, _)) = matched.iter().find(|(_, &count)| count == 0) {
        anyhow::bail!("holdout accession {missing} matches no corpus source");
    }
    for (accession, count) in &matched {
        eprintln!("foundation_holdout accession={accession} records={count}");
    }
    Ok(held_out)
}

/// `n` indices spread evenly over `indices` (all of them when `n >= len`), in order.
fn spread_sample(indices: &[usize], n: usize) -> Vec<usize> {
    if n >= indices.len() {
        return indices.to_vec();
    }
    (0..n).map(|i| indices[i * indices.len() / n]).collect()
}

fn is_zero(value: &usize) -> bool {
    *value == 0
}

fn has_ccs_label(record: &FoundationTrainingRecord) -> bool {
    record.ccs.is_some_and(f32::is_finite)
}

/// Add CCS-labelled `pool` records, spread evenly over all of them, until `sample` holds
/// `minimum` CCS-labelled records (or the pool is exhausted). `sample` stays sorted. Returns the
/// added records, which metrics score for CCS only (they may carry RT or fragment labels too).
fn add_ccs_floor(
    sample: &mut Vec<usize>,
    pool: &[usize],
    records: &[FoundationTrainingRecord],
    minimum: usize,
) -> std::collections::HashSet<usize> {
    let have = sample
        .iter()
        .filter(|&&i| has_ccs_label(&records[i]))
        .count();
    if have >= minimum {
        return Default::default();
    }
    let taken: std::collections::HashSet<usize> = sample.iter().copied().collect();
    let candidates: Vec<usize> = pool
        .iter()
        .copied()
        .filter(|i| has_ccs_label(&records[*i]) && !taken.contains(i))
        .collect();
    let added = spread_sample(&candidates, minimum - have);
    sample.extend(&added);
    sample.sort_unstable();
    added.into_iter().collect()
}

/// The record with its RT and fragment labels removed (CCS label kept).
fn ccs_only_record(record: &FoundationTrainingRecord) -> FoundationTrainingRecord {
    let mut record = record.clone();
    record.retention_time = Default::default();
    record.fragments.clear();
    record.observed_spectrum_peaks.clear();
    record
}

/// The record as a caller that only knows the peptide and charge would send it (the
/// theoretical precursor m/z replaces the measured one, as prediction fills it).
fn blind_record(record: FoundationTrainingRecord) -> FoundationTrainingRecord {
    super::runtime::blind_prediction_record(record)
}

#[allow(clippy::too_many_arguments)]
fn evaluate_partition(
    model: &FoundationModel,
    records: &[FoundationTrainingRecord],
    indices: &[usize],
    ccs_only: &std::collections::HashSet<usize>,
    batch_size: usize,
    max_batches: Option<usize>,
    inverse_limit: usize,
    generation_limit: usize,
    ms2_cosine_epsilon: f64,
    blind: bool,
    inverse_candidates: &[usize],
    device: &Device,
) -> Result<FoundationEvaluationMetrics> {
    let collect_records = |records: &[FoundationTrainingRecord], chunk: &[usize], what: &str| {
        collect_records(records, chunk, what).map(|owned| match blind {
            true => owned.into_iter().map(blind_record).collect(),
            false => owned,
        })
    };
    let mut aggregate = EvaluationAccumulator::default();

    // Forward metrics use the same bounded Validation slice as early-stopping loss,
    // but with clean (uncorrupted) peptide inputs and native-unit predictions.
    for chunk in indices
        .chunks(batch_size)
        .take(max_batches.unwrap_or(usize::MAX))
    {
        let owned = collect_records(records, chunk, "evaluation")?;
        if owned.is_empty() {
            continue;
        }
        aggregate.records += owned.len();
        let predictions = model.predict_records(&owned)?;
        for ((index, record), prediction) in chunk.iter().zip(&owned).zip(&predictions) {
            // CCS-floor records count for CCS only, so RT/MS2 keep the spread population.
            let ccs_view;
            let record = match ccs_only.contains(index) {
                true => {
                    ccs_view = ccs_only_record(record);
                    &ccs_view
                }
                false => record,
            };
            accumulate_forward_metrics(
                &mut aggregate,
                record,
                prediction,
                ms2_cosine_epsilon,
                model.config().rt_objective,
            );
        }
    }

    if aggregate.records == 0 {
        anyhow::bail!("foundation evaluation produced no records");
    }

    // Inverse diagnostics deliberately scan the whole Validation assignment for
    // spectrum-bearing rows before applying their own cap. This prevents a
    // property-heavy prefix of Validation from silently producing zero inverse
    // metrics, while still keeping the engineering/scientific evaluation bounded.
    // `inverse_candidates` is the full Validation partition even when the forward metrics use a
    // spread sample (`indices`), so a sparse sample cannot leave inverse diagnostics empty.
    let inverse_indices = inverse_candidates
        .iter()
        .copied()
        .filter(|&index| {
            records
                .get(index)
                .and_then(FoundationSpectrum::from_training_record)
                .is_some()
        })
        .take(inverse_limit)
        .collect::<Vec<_>>();

    for chunk in inverse_indices.chunks(batch_size) {
        let inverse_records = collect_records(records, chunk, "inverse evaluation")?;
        if inverse_records.is_empty() {
            continue;
        }

        let spectra = inverse_records
            .iter()
            .map(|record| FoundationSpectrum::from_training_record(record).unwrap())
            .collect::<Vec<_>>();
        let spectrum_batch = model.spectrum_collator().collate(&spectra, device)?;
        let peptides = inverse_records
            .iter()
            .map(|record| record.peptidoform.clone())
            .collect::<Vec<_>>();
        let causal_batch = model.causal_collator().collate(&peptides, device)?;
        let clean = model
            .peptide_collator()
            .collate(&inverse_records, device, 0)?;
        let inverse_output =
            model.inverse_forward_t(&causal_batch, &spectrum_batch, &clean.context, false)?;

        let sequence_nlls = foundation_causal_sequence_mean_nlls(&inverse_output, &causal_batch)?
            .to_vec1::<f32>()?;
        for value in sequence_nlls {
            if value.is_finite() {
                aggregate.inverse_nll_sum += f64::from(value);
                aggregate.inverse_sequence_count += 1;
            }
        }

        for (correct, active) in
            foundation_causal_sequence_token_accuracy(&inverse_output, &causal_batch)?
        {
            if active == 0 {
                continue;
            }
            aggregate.inverse_tf_token_correct += correct;
            aggregate.inverse_tf_token_total += active;
            aggregate.inverse_tf_sequence_count += 1;
            if correct == active {
                aggregate.inverse_tf_sequence_exact += 1;
            }
        }

        let ptm_sites = causal_batch
            .target_modification_mask
            .sum_all()?
            .to_scalar::<f32>()?;
        if ptm_sites > 0.0 && ptm_sites.is_finite() {
            let scaled_mse = model
                .inverse_mass_loss(&inverse_output, &causal_batch)?
                .to_scalar::<f32>()?;
            if scaled_mse.is_finite() {
                aggregate.inverse_ptm_scaled_squared_error_sum +=
                    f64::from(scaled_mse) * f64::from(ptm_sites);
                aggregate.inverse_ptm_site_count += ptm_sites.round() as usize;
            }
        }

        if inverse_records.len() > 1 {
            let peptide_output = model.forward_properties_t(&clean.input, &clean.context, false)?;
            let spectrum_projection = model.project_spectrum(&inverse_output.spectrum_embedding)?;
            accumulate_retrieval_metrics(
                &mut aggregate,
                &peptide_output.contrastive_projection,
                &spectrum_projection,
            )?;
        }

        for record in &inverse_records {
            if aggregate.generation_attempts >= generation_limit {
                break;
            }
            aggregate.generation_attempts += 1;
            if let Ok(generated) = model.generate_peptide(record) {
                aggregate.generation_successes += 1;
                aggregate.generation_length_sum += generated.sequence.chars().count();
                if generated.sequence == record.peptidoform.sequence {
                    aggregate.generation_exact += 1;
                }
                if il_equivalent(&generated.sequence, &record.peptidoform.sequence) {
                    aggregate.generation_il_equivalent += 1;
                }
            }
        }
    }

    Ok(aggregate.finish())
}

fn collect_records(
    records: &[FoundationTrainingRecord],
    indices: &[usize],
    context: &str,
) -> Result<Vec<FoundationTrainingRecord>> {
    indices
        .iter()
        .map(|&index| {
            records.get(index).cloned().ok_or_else(|| {
                anyhow::anyhow!("foundation {context} record index {index} is out of bounds")
            })
        })
        .collect()
}

fn accumulate_forward_metrics(
    aggregate: &mut EvaluationAccumulator,
    record: &FoundationTrainingRecord,
    prediction: &crate::models::model_interface::PredictionOutput,
    cosine_epsilon: f64,
    rt_objective: RetentionTimeObjective,
) {
    if let (Some(target), Some(predicted)) = (
        rt_objective
            .target(&record.retention_time)
            .filter(|value| value.is_finite()),
        prediction.rt.filter(|value| value.is_finite()),
    ) {
        let error = f64::from(predicted - target);
        aggregate.rt_abs_error_sum += error.abs();
        aggregate.rt_squared_error_sum += error * error;
        aggregate.rt_count += 1;
    }

    if let (Some(target), Some(predicted)) = (
        record.ccs.filter(|value| value.is_finite()),
        prediction.ccs.filter(|value| value.is_finite()),
    ) {
        let error = f64::from(predicted - target);
        aggregate.ccs_abs_error_sum += error.abs();
        aggregate.ccs_squared_error_sum += error * error;
        aggregate.ccs_signed_error_sum += error;
        aggregate.ccs_count += 1;
        if target > 0.0 {
            aggregate.ccs_relative_errors.push((
                record.context.charge.unwrap_or(0),
                100.0 * error.abs() / f64::from(target),
            ));
        }
    }

    let Some(predicted) = prediction.ms2.as_ref() else {
        return;
    };
    let Some(channels) = predicted.first().map(Vec::len) else {
        return;
    };
    if channels == 0 {
        return;
    }
    let cleavage = predicted.len();
    let mut target = vec![vec![None::<f32>; channels]; cleavage];
    for fragment in &record.fragments {
        if fragment.cleavage_index < cleavage
            && fragment.channel < channels
            && fragment.intensity.is_finite()
        {
            target[fragment.cleavage_index][fragment.channel] = Some(fragment.intensity);
        }
    }

    let mut dot = 0.0f64;
    let mut prediction_norm = 0.0f64;
    let mut target_norm = 0.0f64;
    let mut points = 0usize;
    let mut pred_values = Vec::new();
    let mut target_values = Vec::new();
    for cleavage_index in 0..cleavage {
        for channel in 0..channels {
            let Some(target_value) = target[cleavage_index][channel] else {
                continue;
            };
            let predicted_value = predicted[cleavage_index][channel];
            if !predicted_value.is_finite() {
                continue;
            }
            let p = f64::from(predicted_value);
            let t = f64::from(target_value);
            let error = p - t;
            aggregate.ms2_squared_error_sum += error * error;
            aggregate.ms2_point_count += 1;
            dot += p * t;
            prediction_norm += p * p;
            target_norm += t * t;
            pred_values.push(p);
            target_values.push(t);
            points += 1;
        }
    }
    if points > 0 {
        let denominator =
            (prediction_norm + cosine_epsilon).sqrt() * (target_norm + cosine_epsilon).sqrt();
        if denominator > 0.0 && denominator.is_finite() {
            let cosine = (dot / denominator).clamp(-1.0, 1.0);
            if cosine.is_finite() {
                aggregate.ms2_cosine_sum += cosine;
                aggregate.ms2_spectral_angle_sum +=
                    1.0 - (2.0 / std::f64::consts::PI) * cosine.acos();
                aggregate.ms2_spectrum_count += 1;
                if let Some(pearson) = pearson_correlation(&pred_values, &target_values) {
                    aggregate.ms2_pearson_sum += pearson;
                    aggregate.ms2_pearson_count += 1;
                }
            }
        }
    }
}

fn pearson_correlation(left: &[f64], right: &[f64]) -> Option<f64> {
    if left.len() != right.len() || left.len() < 2 {
        return None;
    }
    let n = left.len() as f64;
    let left_mean = left.iter().sum::<f64>() / n;
    let right_mean = right.iter().sum::<f64>() / n;
    let mut covariance = 0.0;
    let mut left_variance = 0.0;
    let mut right_variance = 0.0;
    for (&a, &b) in left.iter().zip(right) {
        let da = a - left_mean;
        let db = b - right_mean;
        covariance += da * db;
        left_variance += da * da;
        right_variance += db * db;
    }
    let denominator = (left_variance * right_variance).sqrt();
    (denominator > 0.0 && denominator.is_finite())
        .then(|| (covariance / denominator).clamp(-1.0, 1.0))
}

fn accumulate_retrieval_metrics(
    aggregate: &mut EvaluationAccumulator,
    peptide_projection: &Tensor,
    spectrum_projection: &Tensor,
) -> Result<()> {
    let peptides = peptide_projection.to_vec2::<f32>()?;
    let spectra = spectrum_projection.to_vec2::<f32>()?;
    if peptides.len() != spectra.len() || peptides.len() < 2 {
        return Ok(());
    }
    if peptides.first().map(Vec::len) != spectra.first().map(Vec::len) {
        anyhow::bail!("foundation cross-modal retrieval projection dimensions differ");
    }
    let peptide_norm = l2_normalize_rows(&peptides);
    let spectrum_norm = l2_normalize_rows(&spectra);
    if peptide_norm.iter().any(Option::is_none) || spectrum_norm.iter().any(Option::is_none) {
        return Ok(());
    }
    let peptide_norm = peptide_norm.into_iter().flatten().collect::<Vec<_>>();
    let spectrum_norm = spectrum_norm.into_iter().flatten().collect::<Vec<_>>();
    accumulate_retrieval_direction(aggregate, &peptide_norm, &spectrum_norm);
    accumulate_retrieval_direction(aggregate, &spectrum_norm, &peptide_norm);
    Ok(())
}

fn accumulate_retrieval_direction(
    aggregate: &mut EvaluationAccumulator,
    queries: &[Vec<f64>],
    candidates: &[Vec<f64>],
) {
    for (index, query) in queries.iter().enumerate() {
        let positive = dot_product(query, &candidates[index]);
        let mut better = 0usize;
        for (candidate_index, candidate) in candidates.iter().enumerate() {
            if candidate_index != index && dot_product(query, candidate) > positive {
                better += 1;
            }
        }
        let rank = better + 1;
        aggregate.retrieval_queries += 1;
        if rank == 1 {
            aggregate.retrieval_top1_count += 1;
        }
        aggregate.retrieval_reciprocal_rank_sum += 1.0 / rank as f64;
    }
}

fn l2_normalize_rows(rows: &[Vec<f32>]) -> Vec<Option<Vec<f64>>> {
    rows.iter()
        .map(|row| {
            let norm = row
                .iter()
                .map(|value| f64::from(*value).powi(2))
                .sum::<f64>()
                .sqrt();
            if !(norm > 0.0 && norm.is_finite()) {
                return None;
            }
            Some(row.iter().map(|value| f64::from(*value) / norm).collect())
        })
        .collect()
}

fn dot_product(left: &[f64], right: &[f64]) -> f64 {
    left.iter().zip(right).map(|(a, b)| a * b).sum()
}

fn il_equivalent(left: &str, right: &str) -> bool {
    left.chars().count() == right.chars().count()
        && left
            .chars()
            .zip(right.chars())
            .all(|(a, b)| canonical_il(a) == canonical_il(b))
}

fn canonical_il(residue: char) -> char {
    if matches!(residue, 'I' | 'L') {
        'J'
    } else {
        residue
    }
}

fn ratio(sum: f64, count: usize) -> Option<f64> {
    if count > 0 {
        Some(sum / count as f64)
    } else {
        None
    }
}

fn optional_metric(value: Option<f64>) -> String {
    value
        .map(|value| format!("{value:.6}"))
        .unwrap_or_else(|| "NA".to_string())
}

fn append_validation_metrics(
    path: &Path,
    epoch: usize,
    metrics: FoundationEvaluationMetrics,
) -> Result<()> {
    let mut file = OpenOptions::new().append(true).open(path)?;
    writeln!(
        file,
        "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
        epoch,
        metrics.records,
        metrics.rt_count,
        tsv_metric(metrics.rt_mae_native),
        tsv_metric(metrics.rt_rmse_native),
        metrics.ccs_count,
        tsv_metric(metrics.ccs_mae),
        tsv_metric(metrics.ccs_rmse),
        metrics.ms2_point_count,
        tsv_metric(metrics.ms2_rmse),
        metrics.ms2_spectrum_count,
        tsv_metric(metrics.ms2_cosine_similarity),
        tsv_metric(metrics.ms2_spectral_angle),
        tsv_metric(metrics.ms2_pearson),
        metrics.inverse_sequence_count,
        tsv_metric(metrics.inverse_mean_nll),
        tsv_metric(metrics.inverse_teacher_forced_token_accuracy),
        tsv_metric(metrics.inverse_teacher_forced_sequence_exact_rate),
        metrics.inverse_ptm_site_count,
        tsv_metric(metrics.inverse_ptm_mass_rmse_da),
        metrics.retrieval_queries,
        tsv_metric(metrics.retrieval_top1_accuracy),
        tsv_metric(metrics.retrieval_mrr),
        metrics.generation_attempts,
        tsv_metric(metrics.generation_success_rate),
        tsv_metric(metrics.generation_sequence_exact_rate),
        tsv_metric(metrics.generation_sequence_il_equivalent_rate),
        tsv_metric(metrics.generation_mean_length),
        tsv_metric(metrics.ccs_bias),
        tsv_metric(metrics.ccs_median_relative_error_pct),
        tsv_metric(metrics.ccs_mean_relative_error_pct),
        tsv_metric(metrics.ccs_median_relative_error_pct_z2),
        tsv_metric(metrics.ccs_median_relative_error_pct_z3),
        tsv_metric(metrics.ccs_median_relative_error_pct_z4plus),
    )?;
    Ok(())
}

fn tsv_metric(value: Option<f64>) -> String {
    value.map(|value| format!("{value:.8}")).unwrap_or_default()
}

fn append_history(
    path: &Path,
    epoch: usize,
    train: FoundationEpochLosses,
    validation: FoundationEpochLosses,
) -> Result<()> {
    let mut file = OpenOptions::new().append(true).open(path)?;
    writeln!(
        file,
        "{}\t{:.8}\t{:.8}\t{:.8}\t{:.8}\t{:.8}\t{:.8}\t{:.8}\t{:.8}\t{:.8}\t{:.8}\t{:.8}\t{:.8}",
        epoch,
        train.total,
        train.forward,
        train.inverse,
        train.inverse_ptm_mass,
        train.peptide_contrastive,
        train.cross_modal_alignment,
        validation.total,
        validation.forward,
        validation.inverse,
        validation.inverse_ptm_mass,
        validation.peptide_contrastive,
        validation.cross_modal_alignment,
    )?;
    Ok(())
}

#[cfg(test)]
#[path = "relational_distillation_tests.rs"]
mod relational_distillation_tests;

#[cfg(test)]
mod tests {
    use super::*;

    fn normalization_checkpoint_fixture(label: &str) -> (PathBuf, FoundationCheckpointMetadata) {
        let path = std::env::temp_dir().join(format!(
            "redeem_normalization_{label}_{}",
            std::process::id()
        ));
        fs::create_dir_all(&path).unwrap();
        let mut config = FoundationModelConfig::default();
        config.rt_objective = RetentionTimeObjective::Normalized;
        let fitted = |mean, standard_deviation| FoundationRegressionNormalization {
            strategy: FoundationRegressionNormalizationStrategy::TrainStandardize,
            mean: Some(mean),
            standard_deviation: Some(standard_deviation),
            label_count: 1_000,
            ..Default::default()
        };
        let metadata = FoundationCheckpointMetadata::new(
            config,
            FoundationTargetNormalizationConfig {
                rt: fitted(30.0, 10.0),
                ccs: fitted(400.0, 50.0),
            },
            Vec::new(),
        );
        fs::write(path.join("metadata.yaml"), serde_yaml::to_string(&metadata).unwrap()).unwrap();
        (path, metadata)
    }

    #[test]
    fn normalization_checkpoint_default_fits_only_training_partition() {
        let mut records = spectrum_records();
        records[0].ccs = Some(350.0);
        records[1].retention_time.normalized = Some(10_000.0);
        records[1].ccs = Some(10_000.0);
        let fitted = resolve_target_normalization(
            None, &records, &[0], RetentionTimeObjective::Normalized,
        ).unwrap();
        assert_eq!(fitted.rt.mean, Some(25.0));
        assert_eq!(fitted.ccs.mean, Some(350.0));
        assert_eq!(fitted.rt.label_count, 1);
        assert_eq!(fitted.ccs.label_count, 1);
    }

    #[test]
    fn normalization_checkpoint_preserves_fitted_stats_on_ms2_only_records() {
        let (path, metadata) = normalization_checkpoint_fixture("frozen");
        let mut records = spectrum_records();
        for record in &mut records {
            record.retention_time = Default::default();
            record.ccs = None;
        }
        let before = fs::read(path.join("metadata.yaml")).unwrap();
        let frozen = resolve_target_normalization(
            Some(&path), &records, &[0, 1], RetentionTimeObjective::Normalized,
        ).unwrap();
        assert_eq!(frozen, metadata.target_normalization);
        assert_eq!(before, fs::read(path.join("metadata.yaml")).unwrap());
        let refitted = resolve_target_normalization(
            None, &records, &[0, 1], RetentionTimeObjective::Normalized,
        ).unwrap();
        assert!(!refitted.rt.is_active() && !refitted.ccs.is_active());
        fs::remove_dir_all(path).unwrap();
    }

    #[test]
    fn normalization_checkpoint_rejects_invalid_statistics() {
        let (path, mut metadata) = normalization_checkpoint_fixture("invalid");
        for (scale, expected) in [(Some(-1.0), "positive scale"), (None, "resolved together")] {
            metadata.target_normalization.rt.standard_deviation = scale;
            fs::write(path.join("metadata.yaml"), serde_yaml::to_string(&metadata).unwrap()).unwrap();
            let error = resolve_target_normalization(
                Some(&path), &[], &[], RetentionTimeObjective::Normalized,
            ).unwrap_err().to_string();
            assert!(error.contains(expected), "{error}");
        }
        fs::remove_dir_all(path).unwrap();
    }

    #[test]
    fn normalization_checkpoint_rejects_rt_objective_mismatch() {
        let (path, _) = normalization_checkpoint_fixture("objective");
        let error = resolve_target_normalization(
            Some(&path), &[], &[], RetentionTimeObjective::Harmonized,
        ).unwrap_err().to_string();
        assert!(error.contains("does not match training objective"), "{error}");
        fs::remove_dir_all(path).unwrap();
    }

    #[test]
    fn normalization_checkpoint_rejects_missing_and_malformed_metadata() {
        let (path, _) = normalization_checkpoint_fixture("missing");
        fs::remove_file(path.join("metadata.yaml")).unwrap();
        let resolve = || resolve_target_normalization(
            Some(&path), &[], &[], RetentionTimeObjective::Normalized,
        ).unwrap_err().to_string();
        assert!(resolve().contains("read normalization checkpoint metadata"));
        fs::write(path.join("metadata.yaml"), "model: [not-valid-yaml").unwrap();
        assert!(resolve().contains("parse normalization checkpoint metadata"));
        fs::remove_dir_all(path).unwrap();
    }

    #[test]
    fn normalization_checkpoint_config_is_opt_in_and_round_trips() {
        let mut config = FoundationTrainingConfig::default();
        let mut serialized = serde_json::to_value(&config).unwrap();
        serialized.as_object_mut().unwrap().remove("normalization_checkpoint");
        let historical: FoundationTrainingConfig = serde_json::from_value(serialized).unwrap();
        assert!(historical.normalization_checkpoint.is_none());
        config.normalization_checkpoint = Some(PathBuf::from("reference/epoch_040"));
        let restored: FoundationTrainingConfig = serde_json::from_str(
            &serde_json::to_string(&config).unwrap(),
        ).unwrap();
        assert_eq!(restored.normalization_checkpoint, config.normalization_checkpoint);
    }

    #[test]
    fn holdout_accessions_remove_whole_sources_and_reject_typos() {
        use crate::foundation::corpus::FoundationCorpusSourceSpec;
        let dir = std::env::temp_dir().join(format!("redeem_holdout_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut sources = Vec::new();
        for (id, name) in [
            ("v4_pxd000001_rt", "a.tsv"),
            ("lib", "PXD000002/b.tsv"),
            ("phl", "c.tsv"),
        ] {
            let path = dir.join(name);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(
                &path,
                "ModifiedPeptide\tPrecursorCharge\tNormalizedRetentionTime\nPEPTIDEK\t2\t31.5\nPEPTIDER\t2\t20.0\n",
            )
            .unwrap();
            sources.push(FoundationCorpusSourceSpec {
                id: id.into(),
                path,
                ..FoundationCorpusSourceSpec::default()
            });
        }
        let corpus = load_foundation_corpus(&FoundationCorpusConfig {
            sources,
            ..FoundationCorpusConfig::default()
        })
        .unwrap();
        let held =
            holdout_train_records(&corpus, &["pxd000001".into(), " PXD000002".into()]).unwrap();
        let phl = &corpus.sources[2];
        let expected: std::collections::HashSet<usize> = (0..corpus.records.len())
            .filter(|i| !(phl.record_start..phl.record_start + phl.record_count).contains(i))
            .collect();
        assert_eq!(held, expected);
        assert_eq!(held.len(), 4);
        assert!(holdout_train_records(&corpus, &["PXD999999".into()]).is_err());
        std::fs::remove_dir_all(&dir).ok();

        let mut record = corpus.records[0].clone();
        record.context.instrument_id = Some(3);
        record.context.instrument_name = Some("Q Exactive HF|hcd".into());
        record.context.nce = Some(28.0);
        record.context.charge = Some(2);
        record.context.precursor_mz = Some(1234.5);
        let expected_mz =
            super::super::runtime::theoretical_precursor_mz(&record.peptidoform, 2).unwrap();
        let blind = blind_record(record);
        assert_eq!(
            (
                blind.context.instrument_id,
                blind.context.instrument_name,
                blind.context.nce
            ),
            (Some(0), None, None)
        );
        assert_eq!(blind.context.charge, Some(2));
        // Measured m/z replaced by the theoretical one, as prediction from peptide + charge.
        assert_eq!(blind.context.precursor_mz, Some(expected_mz));

        let all: Vec<usize> = (100..110).collect();
        assert_eq!(spread_sample(&all, 3), [100, 103, 106]);
        assert_eq!(spread_sample(&all, 50), all);
        assert!(spread_sample(&all, 0).is_empty());

        // CCS floor: 2 CCS records already sampled, 3 more spread over the other CCS records.
        let mut records: Vec<FoundationTrainingRecord> =
            (0..20).map(|_| corpus.records[0].clone()).collect();
        for (i, r) in records.iter_mut().enumerate() {
            r.ccs = (i % 2 == 1).then_some(400.0);
        }
        let pool: Vec<usize> = (0..20).collect();
        let mut sample = vec![0, 1, 2, 3];
        let added = add_ccs_floor(&mut sample, &pool, &records, 5);
        assert_eq!(added.len(), 3);
        assert!(added
            .iter()
            .all(|i| ![0, 1, 2, 3].contains(i) && has_ccs_label(&records[*i])));
        assert_eq!(
            sample
                .iter()
                .filter(|&&i| has_ccs_label(&records[i]))
                .count(),
            5
        );
        assert!(sample.windows(2).all(|w| w[0] < w[1]));
        assert!([0, 1, 2, 3].iter().all(|i| sample.contains(i)));
        let before = sample.clone();
        assert!(add_ccs_floor(&mut sample, &pool, &records, 3).is_empty());
        assert_eq!(sample, before);
        // Added records are scored for CCS only.
        let mut labelled = records[1].clone();
        labelled.retention_time.normalized = Some(12.0);
        let view = ccs_only_record(&labelled);
        assert_eq!(view.ccs, Some(400.0));
        assert_eq!(view.retention_time, Default::default());
        assert!(view.fragments.is_empty());

        let errors = [(2, 1.0), (2, 3.0), (3, 4.0), (4, 8.0), (5, 6.0)];
        assert_eq!(median_relative_error(&errors, |_| true), Some(4.0));
        assert_eq!(median_relative_error(&errors, |z| z == 2), Some(2.0));
        assert_eq!(median_relative_error(&errors, |z| z >= 4), Some(7.0));
        assert_eq!(median_relative_error(&errors, |z| z == 1), None);
    }

    #[test]
    fn early_stopping_saves_best_checkpoint_below_min_delta() {
        // min_delta 0.25, patience 2: 0.875 and 0.75 are not significant but are new bests.
        let (mut best, mut reference, mut stale, mut saved) =
            (f64::INFINITY, f64::INFINITY, 0usize, None);
        for loss in [1.0, 0.875, 0.75] {
            let step = early_stopping_step(loss, 0.25, &mut best, &mut reference);
            if step.significant {
                stale = 0;
            } else {
                stale += 1;
            }
            if step.new_best {
                saved = Some(loss);
            }
            if stale >= 2 {
                break;
            }
        }
        assert_eq!(stale, 2);
        assert_eq!(best, 0.75);
        assert_eq!(saved, Some(0.75));
        assert_eq!(reference, 1.0);
    }

    #[test]
    fn default_training_config_enables_forward_inverse_and_alignment() {
        let config = FoundationTrainingConfig::default();
        config.validate().unwrap();
        assert!(config.inverse_weight > 0.0);
        assert!(config.cross_modal_alignment_weight > 0.0);
        assert!(config.peptide_contrastive_weight > 0.0);
        assert_eq!(config.inverse_evaluation_records, 256);
        assert_eq!(config.generation_evaluation_records, 16);
    }

    #[test]
    fn training_config_distillation_fields_round_trip() {
        let mut config = FoundationTrainingConfig::default();
        config.teacher_checkpoint = Some(PathBuf::from("teacher/checkpoint"));
        config.teacher_model = Some(FoundationModelConfig::default());
        config.distillation = FoundationDistillationConfig {
            rt_weight: 0.2,
            ccs_weight: 0.3,
            ms2_weight: 0.4,
            inverse_token_weight: 0.5,
            embedding_weight: 0.6,
        };
        config.teacher_initialization_checkpoint = Some(PathBuf::from("teacher/initialization"));
        config.inverse_weight = 0.0;
        let restored: FoundationTrainingConfig =
            serde_yaml::from_value(serde_yaml::to_value(&config).unwrap()).unwrap();
        assert_eq!(restored.teacher_checkpoint, config.teacher_checkpoint);
        assert_eq!(
            restored.teacher_initialization_checkpoint,
            config.teacher_initialization_checkpoint
        );
        assert_eq!(restored.teacher_model, config.teacher_model);
        assert_eq!(restored.distillation, config.distillation);
        assert_eq!(restored.inverse_weight, 0.0);
    }

    #[test]
    fn unified_defaults_use_research_curriculum_controls() {
        let config = FoundationTrainingConfig::default();
        assert_eq!(
            config.strategy,
            FoundationTrainingStrategy::ResearchCurriculum
        );
        assert_eq!(config.warmup_steps, 500);
        assert!((config.min_learning_rate_ratio - 0.10).abs() < 1e-12);
        assert_eq!(config.max_gradient_norm, Some(1.0));
        assert!(config.mobility_consensus_supervision);
        assert!((scheduled_learning_rate(&config, 0, 10_000) - 4.0e-8).abs() < 1e-12);
        let final_lr = scheduled_learning_rate(&config, 9_999, 10_000);
        assert!(final_lr >= config.learning_rate * config.min_learning_rate_ratio);
        assert!(final_lr < config.learning_rate * 0.101);
    }

    #[test]
    fn historical_training_config_without_curriculum_fields_stays_joint_constant_lr() {
        let mut value = serde_yaml::to_value(FoundationTrainingConfig::default()).unwrap();
        for key in [
            "strategy",
            "warmup_steps",
            "min_learning_rate_ratio",
            "max_gradient_norm",
            "mobility_consensus_supervision",
        ] {
            value
                .as_mapping_mut()
                .unwrap()
                .remove(&serde_yaml::Value::String(key.into()));
        }
        let restored: FoundationTrainingConfig = serde_yaml::from_value(value).unwrap();
        assert_eq!(restored.strategy, FoundationTrainingStrategy::Joint);
        assert_eq!(restored.warmup_steps, 0);
        assert_eq!(restored.min_learning_rate_ratio, 1.0);
        assert_eq!(restored.max_gradient_norm, None);
        assert!(!restored.mobility_consensus_supervision);
    }

    #[test]
    fn property_stage_terms_sum_to_total_value_and_gradient() {
        use super::super::config::FoundationConfig;
        use super::super::data::{FragmentTarget, RetentionTimeLabels, TrainingContext};
        use super::super::featurize::PeptidoformInput;
        use super::super::normalization::FoundationRegressionNormalization;

        let mut model_config = FoundationModelConfig::default();
        model_config.peptide = FoundationConfig {
            max_sequence_len: 16,
            graph_hidden_dim: 16,
            graph_layers: 1,
            model_dim: 32,
            num_attention_heads: 4,
            transformer_ff_dim: 64,
            transformer_layers: 1,
            contrastive_dim: 16,
            dropout: 0.0,
            ..model_config.peptide.clone()
        };
        model_config.inverse.model_dim = 32;
        model_config.inverse.num_attention_heads = 4;
        model_config.inverse.feed_forward_dim = 64;
        model_config.inverse.spectrum_layers = 1;
        model_config.inverse.decoder_layers = 1;
        model_config.inverse.dropout = 0.0;
        let standardize = |mean: f64, sd: f64| FoundationRegressionNormalization {
            strategy: FoundationRegressionNormalizationStrategy::TrainStandardize,
            mean: Some(mean),
            standard_deviation: Some(sd),
            label_count: 10,
            ..FoundationRegressionNormalization::default()
        };
        let normalization = FoundationTargetNormalizationConfig {
            rt: standardize(30.0, 10.0),
            ccs: standardize(450.0, 90.0),
        };
        let model =
            FoundationModel::new(model_config, normalization, Vec::new(), Device::Cpu).unwrap();
        let record = |sequence: &str, rt: f32| FoundationTrainingRecord {
            peptidoform: PeptidoformInput::unmodified(sequence),
            retention_time: RetentionTimeLabels {
                normalized: Some(rt),
                harmonized: None,
                observed_seconds: None,
            },
            ccs: None,
            fragments: vec![
                FragmentTarget {
                    cleavage_index: 1,
                    channel: 0,
                    intensity: 1.0,
                    product_mz: None,
                },
                FragmentTarget {
                    cleavage_index: 2,
                    channel: 1,
                    intensity: 0.4,
                    product_mz: None,
                },
            ],
            observed_spectrum_peaks: Vec::new(),
            context: TrainingContext {
                charge: Some(2),
                nce: Some(27.0),
                ..TrainingContext::default()
            },
            run_id: None,
        };
        let records = vec![record("PEPTIDEK", 25.0), record("ACDEFGHK", 41.0)];
        let config = FoundationTrainingConfig::default();
        let staged = staged_training_config(&config, FoundationCurriculumStage::Property);
        let loss = batch_loss(
            &model,
            &records,
            model.peptide_collator(),
            &staged,
            7,
            true,
            &Device::Cpu,
            None,
        )
        .unwrap();
        let names: Vec<_> = loss.terms.iter().map(|(n, _)| *n).collect();
        assert_eq!(names, ["rt", "ms2", "pair_aux", "chem_summary"]);
        let total = loss.total.to_scalar::<f32>().unwrap();
        let sum: f32 = loss
            .terms
            .iter()
            .map(|(_, t)| t.to_scalar::<f32>().unwrap())
            .sum();
        assert!(
            (total - sum).abs() <= 1e-5 * total.abs().max(1.0),
            "{total} vs {sum}"
        );

        // Gradients are linear: sum of per-term gradients equals the total gradient.
        let opt = FoundationAdamW::new_for_prefixes(
            model.varmap(),
            FoundationAdamWConfig::default(),
            &["peptide."],
        )
        .unwrap();
        let total_grads = loss.total.backward().unwrap();
        let mut dot_sum = 0.0;
        for (_, term) in &loss.terms {
            dot_sum += opt
                .gradient_dot(&term.backward().unwrap(), &total_grads)
                .unwrap();
        }
        let total_sq = opt.gradient_norm(&total_grads).unwrap().powi(2);
        assert!(total_sq > 0.0);
        assert!(
            (dot_sum - total_sq).abs() <= 1e-3 * total_sq,
            "sum of <g_term, g_total> {dot_sum} vs |g_total|^2 {total_sq}"
        );
        probe_term_gradients(&opt, &loss, 0, 0, 0).unwrap();
    }

    #[test]
    fn historical_training_config_without_seed_and_epoch_fields_keeps_defaults() {
        let mut value = serde_yaml::to_value(FoundationTrainingConfig::default()).unwrap();
        value
            .as_mapping_mut()
            .unwrap()
            .remove(&serde_yaml::Value::String("init_seed".into()));
        value
            .as_mapping_mut()
            .unwrap()
            .remove(&serde_yaml::Value::String("save_epoch_checkpoints".into()));
        value
            .as_mapping_mut()
            .unwrap()
            .remove(&serde_yaml::Value::String(
                "term_gradient_probe_every".into(),
            ));
        let restored: FoundationTrainingConfig = serde_yaml::from_value(value).unwrap();
        assert_eq!(restored.init_seed, None);
        assert!(!restored.save_epoch_checkpoints);
        assert_eq!(restored.term_gradient_probe_every, None);
    }

    #[test]
    fn early_stopping_guards_preserve_legacy_defaults_and_reject_invalid_values() {
        let mut value = serde_yaml::to_value(FoundationTrainingConfig::default()).unwrap();
        value
            .as_mapping_mut()
            .unwrap()
            .remove(&serde_yaml::Value::String(
                "early_stopping_min_epochs".into(),
            ));
        value
            .as_mapping_mut()
            .unwrap()
            .remove(&serde_yaml::Value::String(
                "early_stopping_min_delta".into(),
            ));
        let restored: FoundationTrainingConfig = serde_yaml::from_value(value).unwrap();
        assert_eq!(restored.early_stopping_min_epochs, 0);
        assert_eq!(restored.early_stopping_min_delta, 0.0);

        let mut config = FoundationTrainingConfig::default();
        config.epochs = 60;
        config.early_stopping_min_epochs = 30;
        config.early_stopping_min_delta = 1.0e-4;
        config.validate().unwrap();

        config.early_stopping_min_epochs = 61;
        assert!(config.validate().is_err());
        config.early_stopping_min_epochs = 30;
        config.early_stopping_min_delta = -1.0;
        assert!(config.validate().is_err());
        config.early_stopping_min_delta = f64::NAN;
        assert!(config.validate().is_err());
    }

    #[test]
    fn mobility_batch_size_defaults_off_and_rejects_zero() {
        let mut value = serde_yaml::to_value(FoundationTrainingConfig::default()).unwrap();
        value
            .as_mapping_mut()
            .unwrap()
            .remove(&serde_yaml::Value::String("mobility_batch_size".into()));
        let restored: FoundationTrainingConfig = serde_yaml::from_value(value).unwrap();
        assert_eq!(restored.mobility_batch_size, None);
        let mut config = FoundationTrainingConfig::default();
        config.mobility_batch_size = Some(0);
        assert!(config.validate().is_err());
        config.mobility_batch_size = Some(32);
        config.validate().unwrap();
    }

    #[test]
    fn resume_from_epoch_defaults_off_validates_range_and_continues_lr_schedule() {
        let mut value = serde_yaml::to_value(FoundationTrainingConfig::default()).unwrap();
        value
            .as_mapping_mut()
            .unwrap()
            .remove(&serde_yaml::Value::String("resume_from_epoch".into()));
        let restored: FoundationTrainingConfig = serde_yaml::from_value(value).unwrap();
        assert_eq!(restored.resume_from_epoch, None);

        let mut config = FoundationTrainingConfig::default();
        config.epochs = 60;
        for bad in [0, 60, 61] {
            config.resume_from_epoch = Some(bad);
            assert!(config.validate().is_err(), "resume {bad} must be rejected");
        }
        config.resume_from_epoch = Some(40);
        config.validate().unwrap();

        // The resumed run starts at update 40 * cycles * 5. The LR there is exactly the LR an
        // uninterrupted run uses at its first update of epoch 41 (same function, same index).
        let (cycles, planned) = (1024usize, 60 * 1024 * 5);
        let resumed_first = 40 * cycles * 5;
        let lr = scheduled_learning_rate(&config, resumed_first, planned);
        assert!(
            lr < config.learning_rate && lr > config.learning_rate * config.min_learning_rate_ratio
        );
        assert!(scheduled_learning_rate(&config, resumed_first - 1, planned) > lr);
    }

    #[test]
    fn historical_training_config_without_auxiliary_weights_stays_zero_weight() {
        let mut value = serde_yaml::to_value(FoundationTrainingConfig::default()).unwrap();
        for field in [
            "pair_auxiliary_weight",
            "chemistry_summary_weight",
            "conformation_proxy_weight",
        ] {
            value
                .as_mapping_mut()
                .unwrap()
                .remove(&serde_yaml::Value::String(field.into()));
        }
        let restored: FoundationTrainingConfig = serde_yaml::from_value(value).unwrap();
        assert_eq!(restored.pair_auxiliary_weight, 0.0);
        assert_eq!(restored.chemistry_summary_weight, 0.0);
        assert_eq!(restored.conformation_proxy_weight, 0.0);
    }

    #[test]
    fn research_auxiliary_heads_must_be_enabled_for_nonzero_weights() {
        let mut config = FoundationTrainingConfig::default();
        assert_eq!(config.pair_auxiliary_weight, 0.10);
        assert_eq!(config.chemistry_summary_weight, 0.10);
        assert_eq!(config.conformation_proxy_weight, 0.10);
        config.model.auxiliary_supervision_heads = false;
        assert!(config.validate().is_err());
    }

    #[test]
    fn il_equivalence_collapses_only_isoleucine_and_leucine() {
        assert!(il_equivalent("PEPTIDE", "PEPTLDE"));
        assert!(il_equivalent("LLLL", "IIII"));
        assert!(!il_equivalent("PEPTIDE", "PEPTVDE"));
        assert!(!il_equivalent("PEPTIDE", "PEPTIDES"));
    }

    #[test]
    fn retrieval_metrics_reward_diagonal_pairs() {
        let peptide = Tensor::from_vec(vec![1.0f32, 0.0, 0.0, 1.0], (2, 2), &Device::Cpu).unwrap();
        let spectrum = Tensor::from_vec(vec![0.9f32, 0.1, 0.1, 0.9], (2, 2), &Device::Cpu).unwrap();
        let mut metrics = EvaluationAccumulator::default();
        accumulate_retrieval_metrics(&mut metrics, &peptide, &spectrum).unwrap();
        assert_eq!(metrics.retrieval_queries, 4);
        assert_eq!(metrics.retrieval_top1_count, 4);
        assert!((metrics.retrieval_reciprocal_rank_sum - 4.0).abs() < 1e-9);
    }

    #[test]
    fn research_property_batches_are_distinct_and_cover_expected_records() {
        let mut config = FoundationTrainingConfig::default();
        config.batch_size = 8;
        config.property_batch_size = Some(16);
        config.validate().unwrap();
        let indices: Vec<_> = (0..68).collect();
        assert_eq!(research_curriculum_cycles(indices.len(), &config), 2);
        let (a, b) = research_property_batches(&indices, 1, &config);
        assert_eq!(a, &(32..48).collect::<Vec<_>>());
        assert_eq!(b, &(48..64).collect::<Vec<_>>());
        assert!(a.iter().all(|index| !b.contains(index)));
        assert_eq!(a.len(), 16);
        assert_eq!(b.len(), 16);
        config.property_batch_size = None;
        let (a, b) = research_property_batches(&indices, 1, &config);
        assert_eq!(a, b); // Old serialized configs keep the legacy path.
        assert_eq!(research_curriculum_cycles(indices.len(), &config), 9);
        config.property_batch_size = Some(4);
        assert!(config.validate().is_err());
        let mut encoded = serde_yaml::to_value(FoundationTrainingConfig::default()).unwrap();
        encoded
            .as_mapping_mut()
            .unwrap()
            .remove(&serde_yaml::Value::String("property_batch_size".into()));
        let legacy: FoundationTrainingConfig = serde_yaml::from_value(encoded).unwrap();
        assert_eq!(legacy.property_batch_size, None);
    }

    #[test]
    fn training_shuffle_is_seeded_and_permutation_preserving() {
        let mut first = (0..16).collect::<Vec<_>>();
        let mut second = first.clone();
        shuffle_indices(&mut first, 42);
        shuffle_indices(&mut second, 42);
        assert_eq!(first, second);
        first.sort_unstable();
        assert_eq!(first, (0..16).collect::<Vec<_>>());
    }

    #[test]
    fn epoch_order_without_sampling_is_the_historical_shuffle() {
        let train = (0..64).collect::<Vec<_>>();
        let training = FoundationTrainingConfig::default();
        assert!(training.epoch_sampling.is_none());
        let mut expected = train.clone();
        shuffle_indices(&mut expected, training.seed ^ 3);
        assert_eq!(epoch_order(&train, None, &training, 3, &|_| true), expected);
        // Over-length records are dropped after the shuffle, so the remaining order is the
        // historical one (what production run 49531653 trained on).
        let keep = |index: usize| index % 5 != 0;
        let filtered: Vec<usize> = expected.iter().copied().filter(|&i| keep(i)).collect();
        assert_eq!(epoch_order(&train, None, &training, 3, &keep), filtered);
    }

    #[test]
    fn epoch_records_consumed_matches_the_curriculum_prefix() {
        let mut training = FoundationTrainingConfig {
            strategy: FoundationTrainingStrategy::ResearchCurriculum,
            batch_size: 8,
            property_batch_size: Some(16),
            max_train_batches_per_epoch: Some(1024),
            ..Default::default()
        };
        // 1,024 cycles x two property batches of 16 = the production retrain's 32,768.
        assert_eq!(epoch_records_consumed(128_521_946, &training), 32_768);
        assert_eq!(epoch_records_consumed(1_000, &training), 992);
        training.max_train_batches_per_epoch = None;
        assert_eq!(epoch_records_consumed(1_000, &training), 992);
        training.strategy = FoundationTrainingStrategy::Joint;
        assert_eq!(epoch_records_consumed(1_000, &training), 1_000);
        training.max_train_batches_per_epoch = Some(10);
        assert_eq!(epoch_records_consumed(1_000, &training), 80);
    }

    fn tiny_distillation_model(transformer_layers: usize, graph_layers: usize) -> FoundationModel {
        tiny_distillation_model_with(transformer_layers, graph_layers, |_| {})
    }

    fn tiny_distillation_model_with(
        transformer_layers: usize,
        graph_layers: usize,
        customize: impl FnOnce(&mut FoundationModelConfig),
    ) -> FoundationModel {
        use super::super::config::FoundationConfig;
        use super::super::normalization::FoundationRegressionNormalization;

        let mut model_config = FoundationModelConfig::default();
        model_config.peptide = FoundationConfig {
            max_sequence_len: 16,
            graph_hidden_dim: 16,
            graph_layers,
            model_dim: 32,
            num_attention_heads: 4,
            transformer_ff_dim: 64,
            transformer_layers,
            contrastive_dim: 16,
            dropout: 0.0,
            ..model_config.peptide.clone()
        };
        model_config.inverse.model_dim = 32;
        model_config.inverse.num_attention_heads = 4;
        model_config.inverse.feed_forward_dim = 64;
        model_config.inverse.spectrum_layers = 1;
        model_config.inverse.decoder_layers = 1;
        model_config.inverse.dropout = 0.0;
        customize(&mut model_config);
        let standardize = |mean: f64, sd: f64| FoundationRegressionNormalization {
            strategy: FoundationRegressionNormalizationStrategy::TrainStandardize,
            mean: Some(mean),
            standard_deviation: Some(sd),
            label_count: 10,
            ..FoundationRegressionNormalization::default()
        };
        let normalization = FoundationTargetNormalizationConfig {
            rt: standardize(30.0, 10.0),
            ccs: standardize(450.0, 90.0),
        };
        FoundationModel::new(model_config, normalization, Vec::new(), Device::Cpu).unwrap()
    }

    fn spectrum_records() -> Vec<FoundationTrainingRecord> {
        use super::super::data::{
            FragmentTarget, ObservedSpectrumPeak, RetentionTimeLabels, TrainingContext,
        };
        use super::super::featurize::PeptidoformInput;

        let record = |sequence: &str, rt: f32, shift: f32| FoundationTrainingRecord {
            peptidoform: PeptidoformInput::unmodified(sequence),
            retention_time: RetentionTimeLabels {
                normalized: Some(rt),
                harmonized: None,
                observed_seconds: None,
            },
            ccs: None,
            fragments: vec![FragmentTarget {
                cleavage_index: 1,
                channel: 0,
                intensity: 1.0,
                product_mz: None,
            }],
            observed_spectrum_peaks: [175.1f32, 304.2, 401.2, 548.3]
                .iter()
                .map(|&mz| ObservedSpectrumPeak {
                    mz: mz + shift,
                    intensity: 1.0,
                })
                .collect(),
            context: TrainingContext {
                charge: Some(2),
                precursor_mz: Some(480.0 + shift),
                nce: Some(27.0),
                ..TrainingContext::default()
            },
            run_id: None,
        };
        vec![record("PEPTIDEK", 25.0, 0.0), record("ACDEFGHK", 41.0, 3.0)]
    }

    /// Small-corpus smoke gate: a benchmark built from the loaded corpus must round-trip
    /// through write/read and validate against those exact records, with no prebuilt
    /// full-corpus manifest. This is what unblocks QAT / pruning / distillation smokes.
    #[test]
    fn benchmark_built_from_small_corpus_round_trips_and_validates() {
        use super::super::data::RetentionTimeLabels;
        use super::super::featurize::PeptidoformInput;

        let residues = [
            "A", "C", "D", "E", "F", "G", "H", "I", "K", "L", "M", "N", "P", "Q", "R", "S",
        ];
        let records: Vec<FoundationTrainingRecord> = residues
            .iter()
            .enumerate()
            .map(|(i, r)| FoundationTrainingRecord {
                peptidoform: PeptidoformInput::unmodified(format!("{r}EPTIDEK{r}")),
                retention_time: RetentionTimeLabels {
                    normalized: Some(10.0 + i as f32),
                    harmonized: None,
                    observed_seconds: None,
                },
                ccs: None,
                fragments: Vec::new(),
                observed_spectrum_peaks: Vec::new(),
                context: Default::default(),
                run_id: None,
            })
            .collect();

        let split = FoundationSplitConfig {
            validation_fraction: 0.2,
            test_fraction: 0.2,
            ..FoundationSplitConfig::default()
        };
        let manifest = build_foundation_benchmark_manifest(&records, split, false)
            .expect("build benchmark from small corpus");
        assert_eq!(manifest.source_records, records.len());
        // No modified_only filter, so every record is selected.
        assert_eq!(manifest.selected_records, records.len());

        let path = std::env::temp_dir().join(format!(
            "redeem_smoke_benchmark_{}_{}.tsv",
            std::process::id(),
            records.len()
        ));
        manifest.write_tsv(&path).expect("write generated benchmark");
        let reloaded = FoundationBenchmarkManifest::read_tsv(&path).expect("read generated benchmark");
        reloaded
            .validate_against_records(&records)
            .expect("generated benchmark validates against its own corpus");
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn benchmark_build_spec_deserializes_defaults_and_overrides() {
        // Empty mapping: every field must default, so a run can opt in with just
        // `benchmark_build: {}` and get the standard sequence split.
        let defaults: FoundationBenchmarkBuildSpec =
            serde_yaml::from_str("{}").expect("empty benchmark_build spec deserializes");
        assert!(!defaults.modified_only);
        assert!(defaults.write_to.is_none());

        let populated: FoundationBenchmarkBuildSpec = serde_yaml::from_str(
            "modified_only: true\nwrite_to: /tmp/derived_benchmark.tsv\nsplit:\n  validation_fraction: 0.2\n  test_fraction: 0.2\n",
        )
        .expect("populated benchmark_build spec deserializes");
        assert!(populated.modified_only);
        assert_eq!(
            populated.write_to.as_deref(),
            Some(std::path::Path::new("/tmp/derived_benchmark.tsv"))
        );
        assert!((populated.split.validation_fraction - 0.2).abs() < 1e-6);
        assert!((populated.split.test_fraction - 0.2).abs() < 1e-6);
    }

    // Reproduces the prior small-corpus blocker end to end: the real corpus loader
    // materializes records, the benchmark is built from them, and it must validate
    // against those same records (matching source_records count and fingerprints).
    #[test]
    fn benchmark_build_resolves_through_real_corpus_loader() {
        use super::super::corpus::{
            load_foundation_corpus, FoundationCorpusConfig, FoundationCorpusSourceSpec,
        };

        let dir = std::env::temp_dir().join(format!(
            "redeem_smoke_resolve_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let source_path = dir.join("PXD000002_lib.tsv");
        let mut tsv =
            String::from("ModifiedPeptide\tPrecursorCharge\tNormalizedRetentionTime\tInstrument\tRun\n");
        let residues = [
            "A", "C", "D", "E", "F", "G", "H", "I", "K", "L", "M", "N",
        ];
        for (i, r) in residues.iter().enumerate() {
            tsv.push_str(&format!(
                "{r}EPTIDEK{r}\t2\t{:.1}\tq exactive hf\tRun_{i}.raw\n",
                10.0 + i as f32
            ));
        }
        std::fs::write(&source_path, tsv).unwrap();

        let config = FoundationCorpusConfig {
            sources: vec![FoundationCorpusSourceSpec {
                id: "lib".into(),
                path: source_path,
                ..FoundationCorpusSourceSpec::default()
            }],
            ..FoundationCorpusConfig::default()
        };
        let corpus = load_foundation_corpus(&config).expect("load tiny corpus");
        assert_eq!(corpus.records.len(), residues.len());

        let source = FoundationTrainingSource {
            corpus: config,
            benchmark_manifest: None,
            benchmark_build: Some(FoundationBenchmarkBuildSpec {
                split: FoundationSplitConfig {
                    validation_fraction: 0.2,
                    test_fraction: 0.2,
                    ..FoundationSplitConfig::default()
                },
                modified_only: false,
                write_to: None,
            }),
        };
        // The real blocker: build from loader records, then validate against them.
        let benchmark = resolve_foundation_benchmark(&source, &corpus.records)
            .expect("benchmark built from real loader records validates");
        assert_eq!(benchmark.source_records, corpus.records.len());
        assert_eq!(benchmark.selected_records, corpus.records.len());
        // Mirror the training entrypoint's gate: both partitions must be populated.
        assert!(!benchmark.partition_indices(FoundationPartition::Train).is_empty());
        assert!(!benchmark
            .partition_indices(FoundationPartition::Validation)
            .is_empty());

        std::fs::remove_dir_all(&dir).ok();
    }

    /// Inverse distillation must run when only its own weight is positive, and must
    /// not add the native inverse loss in that case.
    #[test]
    fn inverse_distillation_runs_without_native_inverse_loss() {
        let student = tiny_distillation_model(1, 1);
        let teacher = tiny_distillation_model(2, 1);
        let records = spectrum_records();
        let mut staged = staged_training_config(
            &FoundationTrainingConfig::default(),
            FoundationCurriculumStage::Inverse,
        );
        staged.inverse_weight = 0.0;
        staged.distillation.inverse_token_weight = 0.25;
        let loss = batch_loss(
            &student,
            &records,
            student.peptide_collator(),
            &staged,
            7,
            false,
            &Device::Cpu,
            Some(&teacher),
        )
        .unwrap();
        let names: Vec<_> = loss.terms.iter().map(|(name, _)| *name).collect();
        assert!(names.contains(&"inverse_distillation"), "{names:?}");
        assert!(!names.contains(&"inverse"), "{names:?}");
        assert!(
            !names.contains(&"distillation"),
            "no forward teacher pass: {names:?}"
        );
        assert!(loss.scalars.inverse.is_none());
    }

    /// Relational embedding distillation must run when the student is narrower than the
    /// teacher (different model_dim), proving the loss is width-agnostic, and must add an
    /// "embedding" term that scales with the configured weight.
    #[test]
    fn relational_embedding_distillation_is_width_agnostic_and_weighted() {
        // Student model_dim 16, teacher model_dim 32: a projection-free match is only possible
        // because the RKD loss compares [L, L] self-similarity, not raw embeddings.
        let student = tiny_distillation_model_with(1, 1, |config| {
            config.peptide.model_dim = 16;
            config.peptide.num_attention_heads = 2;
        });
        let teacher = tiny_distillation_model(2, 1);
        assert_ne!(
            student.config().peptide.model_dim,
            teacher.config().peptide.model_dim
        );
        let records = spectrum_records();
        let base = staged_training_config(
            &FoundationTrainingConfig::default(),
            FoundationCurriculumStage::Property,
        );
        let run = |embedding_weight: f64| {
            let mut staged = base.clone();
            staged.distillation = FoundationDistillationConfig {
                embedding_weight,
                ..FoundationDistillationConfig::default()
            };
            batch_loss(
                &student,
                &records,
                student.peptide_collator(),
                &staged,
                7,
                false,
                &Device::Cpu,
                Some(&teacher),
            )
            .unwrap()
        };
        let weighted = run(0.5);
        let names: Vec<_> = weighted.terms.iter().map(|(name, _)| *name).collect();
        assert!(names.contains(&"embedding"), "{names:?}");
        // No forward teacher term when only embedding distillation is enabled.
        assert!(!names.contains(&"distillation"), "{names:?}");
        assert!(weighted.total.to_scalar::<f32>().unwrap().is_finite());
        // The embedding term scales linearly with the weight.
        let term = |loss: &BatchLoss| {
            loss.terms
                .iter()
                .find(|(name, _)| *name == "embedding")
                .map(|(_, t)| t.to_scalar::<f32>().unwrap())
                .unwrap()
        };
        let half = term(&weighted);
        let full = term(&run(1.0));
        assert!(
            (full - 2.0 * half).abs() <= 1e-4 * full.abs().max(1.0),
            "embedding term should scale with weight: half={half} full={full}"
        );
    }

    /// RT-only distillation must not trip the shape check on an inactive MS2 term
    /// when the teacher emits a different number of fragment channels.
    #[test]
    fn rt_only_distillation_tolerates_teacher_with_different_ms2_channels() {
        let student = tiny_distillation_model(1, 1);
        let teacher =
            tiny_distillation_model_with(2, 1, |config| config.peptide.ms2_fragment_channels = 4);
        assert_ne!(
            student.config().peptide.ms2_fragment_channels,
            teacher.config().peptide.ms2_fragment_channels
        );
        let records = spectrum_records();
        let base = staged_training_config(
            &FoundationTrainingConfig::default(),
            FoundationCurriculumStage::Property,
        );
        let run = |ms2_weight: f64| {
            let mut staged = base.clone();
            staged.distillation = FoundationDistillationConfig {
                rt_weight: 0.5,
                ms2_weight,
                ..FoundationDistillationConfig::default()
            };
            batch_loss(
                &student,
                &records,
                student.peptide_collator(),
                &staged,
                7,
                false,
                &Device::Cpu,
                Some(&teacher),
            )
        };
        let rt_only = run(0.0).expect("RT-only distillation must ignore MS2 shape");
        assert!(rt_only.total.to_scalar::<f32>().unwrap().is_finite());
        assert!(
            run(0.5).is_err(),
            "active MS2 term still enforces matching shapes"
        );
    }

    /// The inverse-token distillation term must be added to the total only when a
    /// teacher is present and the weight is positive, scale linearly with the weight,
    /// and send no gradient into the frozen teacher.
    #[test]
    fn inverse_token_distillation_term_is_gated_weighted_and_teacher_frozen() {
        let student = tiny_distillation_model(1, 1);
        let teacher = tiny_distillation_model(2, 1);
        let records = spectrum_records();
        let mut config = FoundationTrainingConfig::default();
        config.distillation = FoundationDistillationConfig {
            inverse_token_weight: 0.25,
            ..FoundationDistillationConfig::default()
        };
        let staged = staged_training_config(&config, FoundationCurriculumStage::Inverse);
        assert!(staged.inverse_weight > 0.0);
        let run = |teacher: Option<&FoundationModel>, weight: f64| {
            let mut staged = staged.clone();
            staged.distillation.inverse_token_weight = weight;
            batch_loss(
                &student,
                &records,
                student.peptide_collator(),
                &staged,
                7,
                false,
                &Device::Cpu,
                teacher,
            )
            .unwrap()
        };
        let term = |loss: &BatchLoss| {
            loss.terms
                .iter()
                .find(|(name, _)| *name == "inverse_distillation")
                .map(|(_, t)| t.to_scalar::<f32>().unwrap())
        };

        let no_teacher = run(None, 0.25);
        assert!(term(&no_teacher).is_none(), "no teacher, no term");
        let zero_weight = run(Some(&teacher), 0.0);
        assert!(term(&zero_weight).is_none(), "zero weight, no term");

        let quarter = run(Some(&teacher), 0.25);
        let half = run(Some(&teacher), 0.5);
        let quarter_term = term(&quarter).expect("term present");
        let half_term = term(&half).expect("term present");
        assert!(quarter_term.is_finite() && quarter_term > 0.0);
        assert!(
            (half_term - 2.0 * quarter_term).abs() <= 1e-5 * half_term.abs().max(1.0),
            "weighted term must scale linearly: {quarter_term} vs {half_term}"
        );
        let total = quarter.total.to_scalar::<f32>().unwrap();
        let sum: f32 = quarter
            .terms
            .iter()
            .map(|(_, t)| t.to_scalar::<f32>().unwrap())
            .sum();
        assert!(
            (total - sum).abs() <= 1e-5 * total.abs().max(1.0),
            "terms must sum to total: {total} vs {sum}"
        );

        let distillation = quarter
            .terms
            .iter()
            .find(|(name, _)| *name == "inverse_distillation")
            .unwrap()
            .1
            .clone();
        let grads = distillation.backward().unwrap();
        let student_has_gradient = student
            .varmap()
            .all_vars()
            .iter()
            .any(|var| grads.get(var.as_tensor()).is_some());
        assert!(student_has_gradient, "distillation must train the student");
        let teacher_has_gradient = teacher
            .varmap()
            .all_vars()
            .iter()
            .any(|var| grads.get(var.as_tensor()).is_some());
        assert!(!teacher_has_gradient, "teacher must stay frozen");
    }

    /// Shape-compatible warm start copies shared tensors exactly, skips student-only
    /// tensors, and counts teacher-only tensors without failing.
    #[test]
    fn compatible_warm_start_copies_shared_tensors_and_reports_counts() {
        let teacher = tiny_distillation_model(2, 2);
        let dir =
            std::env::temp_dir().join(format!("redeem_compat_warm_start_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let metadata = FoundationCheckpointMetadata {
            schema: "redeem.foundation.model".into(),
            model: teacher.config().clone(),
            target_normalization: teacher.target_normalization(),
            completed_epochs: 1,
            best_validation_loss: None,
            corpus_fingerprint: None,
            benchmark_fingerprint: None,
            instrument_names: Vec::new(),
        };
        teacher.save_checkpoint(&dir, &metadata).unwrap();

        let mut student = tiny_distillation_model(1, 1);
        let teacher_vars = teacher.varmap().data().lock().unwrap().clone();
        let student_names: Vec<String> = student
            .varmap()
            .data()
            .lock()
            .unwrap()
            .keys()
            .cloned()
            .collect();
        let report = student.load_compatible_weights(&dir).unwrap();
        let _ = std::fs::remove_dir_all(&dir);

        assert_eq!(
            report.loaded_variables + report.missing_student_variables + report.shape_mismatches,
            student_names.len()
        );
        assert!(report.loaded_variables > 0);
        assert!(
            report.ignored_teacher_variables > 0,
            "deeper teacher layers must be ignored"
        );
        assert_eq!(report.missing_student_variables, 0);
        assert_eq!(report.shape_mismatches, 0);

        let student_vars = student.varmap().data().lock().unwrap();
        let mut checked = 0;
        for (name, var) in student_vars.iter() {
            let source = teacher_vars.get(name).expect("shared tensor");
            let diff = (var.as_tensor() - source.as_tensor())
                .unwrap()
                .abs()
                .unwrap()
                .max_all()
                .unwrap()
                .to_scalar::<f32>()
                .unwrap();
            assert_eq!(diff, 0.0, "tensor {name} must be copied exactly");
            checked += 1;
        }
        assert_eq!(checked, report.loaded_variables);
    }

    #[test]
    fn distillation_weights_reject_negative_and_non_finite_values() {
        for bad in [-0.1, f64::NAN, f64::INFINITY] {
            for field in 0..4 {
                let mut config = FoundationDistillationConfig::default();
                match field {
                    0 => config.rt_weight = bad,
                    1 => config.ccs_weight = bad,
                    2 => config.ms2_weight = bad,
                    _ => config.inverse_token_weight = bad,
                }
                assert!(config.validate().is_err(), "field {field} value {bad}");
            }
        }
        assert!(FoundationDistillationConfig::default().validate().is_ok());
    }

    /// The forward RT/CCS/MS2 teacher term must appear only with a teacher, be zero
    /// when all forward weights are zero, train the student, and leave the teacher frozen.
    #[test]
    fn forward_distillation_term_is_gated_and_teacher_frozen() {
        let student = tiny_distillation_model(1, 1);
        let teacher = tiny_distillation_model(2, 1);
        let records = spectrum_records();
        let base = staged_training_config(
            &FoundationTrainingConfig::default(),
            FoundationCurriculumStage::Property,
        );
        let run = |teacher: Option<&FoundationModel>, weight: f64| {
            let mut staged = base.clone();
            staged.distillation = FoundationDistillationConfig {
                rt_weight: weight,
                ccs_weight: weight,
                ms2_weight: weight,
                inverse_token_weight: 0.0,
                embedding_weight: 0.0,
            };
            batch_loss(
                &student,
                &records,
                student.peptide_collator(),
                &staged,
                7,
                false,
                &Device::Cpu,
                teacher,
            )
            .unwrap()
        };
        let term = |loss: &BatchLoss| {
            loss.terms
                .iter()
                .find(|(name, _)| *name == "distillation")
                .map(|(_, t)| t.clone())
        };

        assert!(term(&run(None, 0.5)).is_none(), "no teacher, no term");
        assert!(
            term(&run(Some(&teacher), 0.0)).is_none(),
            "zero forward weights skip the forward teacher pass"
        );

        let quarter = run(Some(&teacher), 0.25);
        let half = term(&run(Some(&teacher), 0.5))
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        let weighted = term(&quarter).unwrap();
        let quarter_value = weighted.to_scalar::<f32>().unwrap();
        assert!(quarter_value.is_finite() && quarter_value > 0.0);
        assert!(
            (half - 2.0 * quarter_value).abs() <= 1e-4 * half.abs().max(1.0),
            "forward distillation must scale linearly: {quarter_value} vs {half}"
        );
        let total = quarter.total.to_scalar::<f32>().unwrap();
        let sum: f32 = quarter
            .terms
            .iter()
            .map(|(_, t)| t.to_scalar::<f32>().unwrap())
            .sum();
        assert!(
            (total - sum).abs() <= 1e-5 * total.abs().max(1.0),
            "terms must sum to total: {total} vs {sum}"
        );

        let grads = weighted.backward().unwrap();
        assert!(student
            .varmap()
            .all_vars()
            .iter()
            .any(|var| grads.get(var.as_tensor()).is_some()));
        assert!(!teacher
            .varmap()
            .all_vars()
            .iter()
            .any(|var| grads.get(var.as_tensor()).is_some()));
    }

    /// The telemetry dump runs every lane (forward, embeddings, inverse, generation,
    /// weights) on a tiny model and publishes parseable JSON without a partial file.
    #[test]
    fn telemetry_writer_dumps_every_lane_for_fixed_samples() {
        let model = tiny_distillation_model(1, 1);
        let mut records = spectrum_records();
        records[0].ccs = Some(420.0);
        let dir = std::env::temp_dir().join(format!("redeem_telemetry_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let config = FoundationTelemetryConfig {
            generation_records: 1,
            retrieval_top_k: 2,
            ..FoundationTelemetryConfig::default()
        };
        let writer =
            FoundationTelemetryWriter::new(&dir, config, &records, &[0, 1], 4, 1.0e-8).unwrap();
        assert!(writer.should_write(1));
        let context = TelemetryEpochContext {
            epoch: 1,
            global_update: 7,
            learning_rate: 1.0e-4,
        };
        let path = writer
            .write_epoch(&model, &records, context, &Device::Cpu)
            .unwrap();
        assert_eq!(path, dir.join("telemetry/epoch_001.json"));
        assert!(!dir.join("telemetry/epoch_001.json.partial").exists());
        let json: serde_json::Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        assert_eq!(json["schema"], "redeem.foundation.telemetry/v1");
        assert_eq!(json["global_update"], 7);
        assert_eq!(json["errors"].as_array().unwrap().len(), 0);
        assert!(json["weights"].as_array().unwrap().len() > 10);
        let forward = json["forward"].as_array().unwrap();
        assert_eq!(forward.len(), 2);
        assert_eq!(forward[0]["peptidoform"], "PEPTIDEK");
        assert_eq!(forward[0]["ccs_target"], 420.0);
        assert!(forward[0]["rt_pred"].is_number());
        assert_eq!(forward[0]["ms2_predicted"].as_array().unwrap().len(), 7);
        let matrices = json["forward_embeddings"]["matrices"].as_array().unwrap();
        assert_eq!(matrices[1][0], "contrastive");
        assert_eq!(matrices[1][1].as_array().unwrap().len(), 2);
        let inverse = json["inverse"].as_array().unwrap();
        assert_eq!(inverse.len(), 2);
        let rank = inverse[0]["retrieval_rank"].as_u64().unwrap();
        assert!((1..=2).contains(&rank));
        assert_eq!(inverse[0]["retrieval_top_k"].as_array().unwrap().len(), 2);
        assert!(inverse[0]["nll"].is_number());
        // Attempted decodes always report exactness (a failed decode counts as false).
        assert_eq!(inverse[0]["generation_attempted"], true);
        assert!(inverse[0]["generated_exact"].is_boolean());
        assert_eq!(
            inverse[0]["generated"].is_null(),
            inverse[0]["generation_error"].is_string()
        );
        assert_eq!(inverse[1]["generation_attempted"], false);
        assert!(inverse[1]["generated_exact"].is_null());
        assert_eq!(inverse[1]["peaks"].as_array().unwrap().len(), 4);
        let _ = fs::remove_dir_all(&dir);
    }

}
