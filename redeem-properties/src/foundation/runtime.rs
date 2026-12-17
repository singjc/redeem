//! Trainable end-to-end foundation model and inference helpers.
//!
//! The model deliberately reuses the production peptide multi-task encoder and
//! spectrum-conditioned causal decoder already present in ReDeeM. A small
//! learned projection aligns both modalities in one contrastive space.

use super::causal::{
    foundation_causal_sequence_mean_nlls, FoundationCausalBatch, FoundationCausalInputBatch,
    FoundationCausalOutput, PeptideSpectrumCausalModel,
};
use super::collate::{FoundationCollator, FoundationCollatorConfig, FoundationCorruptionConfig};
use super::config::{FoundationCcsContextMode, FoundationConfig, FoundationMs2OutputActivation};
use super::data::{
    FoundationTrainingRecord, RetentionTimeLabels, RetentionTimeObjective, TrainingContext,
};
use super::diffusion::{
    foundation_diffusion_token_mass_da, foundation_diffusion_token_residue,
    foundation_peptidoform_neutral_mass, foundation_precursor_neutral_mass,
    FoundationDiffusionConfig, FoundationDiffusionVocabulary, FOUNDATION_DIFFUSION_EOS,
    FOUNDATION_DIFFUSION_MASK, FOUNDATION_DIFFUSION_OPEN_CTERM_MOD,
    FOUNDATION_DIFFUSION_OPEN_NTERM_MOD, FOUNDATION_DIFFUSION_OPEN_RESIDUE_MOD,
    FOUNDATION_DIFFUSION_PAD, FOUNDATION_PEPTIDE_WATER_MASS_DA, FOUNDATION_OPEN_PTM_MASS_SCALE_DA,
    FOUNDATION_OPEN_PTM_VOCAB_SIZE,
};
#[cfg(feature = "onnx-export")]
use super::export::FoundationExportManifest;
#[cfg(feature = "onnx-export")]
use super::export_onnx::{
    build_foundation_forward_graph_from_tensors, export_foundation_forward_graph,
    native_checkpoint_export_name, FoundationEncoderExportBoundary, FoundationEncoderExportOutputs,
    FoundationExportContext, FoundationExportInitializers, FoundationModelExport,
    FoundationTensorTable,
};
use super::featurize::{FoundationModification, FoundationModificationSite, PeptidoformInput};
use super::model::{
    FoundationMultiTaskOutput, PeptideFoundationMultiTaskModel, PrecursorContextBatch,
};
use super::normalization::FoundationTargetNormalizationConfig;
use super::pair_encoder::{PairTaskAuxiliaryPredictions, PairTaskPeptideModel};
use super::spectrum::{FoundationSpectrum, FoundationSpectrumBatch, FoundationSpectrumCollator};
use crate::models::model_interface::{
    PredictionInput, PredictionModel, PredictionModificationSite, PredictionOutput,
};
use anyhow::{Context, Result};
use candle_core::{DType, Device, Module, Tensor, Var};
use candle_nn::{self as nn, Linear, VarBuilder, VarMap};
#[cfg(feature = "onnx-export")]
use candle_onnx_export::ExportOptions;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;

const CHECKPOINT_SCHEMA: &str = "redeem.foundation.model";
const PROTON_MASS_DA: f64 = 1.007_276_466_77;

/// Production peptide representation used by the end-to-end foundation model.
///
/// Missing values in checkpoints created before the pair-backbone restoration
/// deserialize as `ResidueTransformer`, preserving those checkpoints exactly.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FoundationPeptideBackbone {
    #[default]
    ResidueTransformer,
    ResiduePairTaskTokens,
}

fn legacy_peptide_backbone() -> FoundationPeptideBackbone {
    FoundationPeptideBackbone::ResidueTransformer
}

/// Native specialist heads distilled from the successful v0.51/v0.52 research
/// architecture.  These are ordinary trainable components of the production
/// model; they do not depend on historical teacher or parent checkpoints.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(default)]
pub struct FoundationSpecialistConfig {
    pub enabled: bool,
    pub rt: bool,
    pub ms2: bool,
    pub mobility_ccs: bool,
    /// Keep the trainable pair-head MS2 surface and learn a gated specialist
    /// correction. Missing on old serialized checkpoints => replacement mode.
    #[serde(default)]
    pub ms2_residual_blend: bool,
    /// Opt-in v0.51-style fragment tokens: one token per (cleavage, channel) with a
    /// learned channel embedding (ion series and fragment charge are fixed per channel)
    /// plus a precursor-charge embedding, then one transformer block over all tokens and
    /// 1-output heads. `false` (default and all older checkpoints) keeps one token per
    /// cleavage with 8-output heads.
    #[serde(default)]
    pub ms2_fragment_tokens: bool,
    /// Opt-in CCS length/mass prior: a zero-initialized linear path from explicit peptide
    /// length, neutral mass, sqrt(mass), length x charge and their presence flags into the
    /// mobility specialist hidden layer. `false` (default and all older checkpoints) keeps
    /// the historical specialist with no new variables.
    #[serde(default)]
    pub mobility_length_mass: bool,
    /// MS2 specialist context Transformer blocks. Default 3 (historical).
    #[serde(default = "default_ms2_context_layers")]
    pub ms2_context_layers: usize,
    /// MS2 specialist fragment Transformer blocks. Default 2 (historical).
    #[serde(default = "default_ms2_fragment_layers")]
    pub ms2_fragment_layers: usize,
    /// Mobility/CCS specialist Transformer blocks. Default 2 (historical).
    #[serde(default = "default_mobility_layers")]
    pub mobility_layers: usize,
    /// Hidden width of the RT and mobility MLP heads. Default 640 (historical).
    #[serde(default = "default_specialist_mlp_hidden")]
    pub mlp_hidden_dim: usize,
    /// Bottleneck width of the RT and mobility MLP heads. Default 320 (historical).
    #[serde(default = "default_specialist_mlp_bottleneck")]
    pub mlp_bottleneck_dim: usize,
}

fn default_ms2_context_layers() -> usize {
    3
}
fn default_ms2_fragment_layers() -> usize {
    2
}
fn default_mobility_layers() -> usize {
    2
}
fn default_specialist_mlp_hidden() -> usize {
    640
}
fn default_specialist_mlp_bottleneck() -> usize {
    320
}

impl Default for FoundationSpecialistConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            rt: true,
            ms2: true,
            mobility_ccs: true,
            ms2_residual_blend: true,
            ms2_fragment_tokens: false,
            mobility_length_mass: false,
            ms2_context_layers: default_ms2_context_layers(),
            ms2_fragment_layers: default_ms2_fragment_layers(),
            mobility_layers: default_mobility_layers(),
            mlp_hidden_dim: default_specialist_mlp_hidden(),
            mlp_bottleneck_dim: default_specialist_mlp_bottleneck(),
        }
    }
}

fn legacy_foundation_specialists() -> FoundationSpecialistConfig {
    FoundationSpecialistConfig {
        enabled: false,
        rt: false,
        ms2: false,
        mobility_ccs: false,
        ms2_residual_blend: false,
        ms2_fragment_tokens: false,
        mobility_length_mass: false,
        ..FoundationSpecialistConfig::default()
    }
}

/// One stable architecture config shared by training and inference.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct FoundationModelConfig {
    /// Peptide encoder plus RT/CCS/MS2 and self-supervision heads.
    pub peptide: FoundationConfig,
    /// Peptide representation used by the production property model.
    #[serde(default = "legacy_peptide_backbone")]
    pub peptide_backbone: FoundationPeptideBackbone,
    /// Native best-of-research specialist heads. Historical checkpoints that
    /// predate these heads deserialize with them disabled.
    #[serde(default = "legacy_foundation_specialists")]
    pub specialists: FoundationSpecialistConfig,
    /// Adds supervised pair, chemistry-summary and conformation heads for new
    /// from-scratch models. Missing in older checkpoint metadata => disabled.
    #[serde(default)]
    pub auxiliary_supervision_heads: bool,
    /// Spectrum encoder plus autoregressive peptide decoder.
    pub inverse: FoundationDiffusionConfig,
    /// Intrinsic RT label the RT head predicts. Older checkpoints omit this field and
    /// keep the source-native `IntrinsicAndObserved` target.
    #[serde(default)]
    pub rt_objective: RetentionTimeObjective,
}

impl Default for FoundationModelConfig {
    fn default() -> Self {
        // Preserve the deep widths/depth that survived the architecture search,
        // without preserving experiment-version types in the production API.
        let mut peptide = FoundationConfig::default();
        peptide.max_sequence_len = 64;
        peptide.max_atoms_per_residue = 24;
        peptide.graph_hidden_dim = 128;
        peptide.graph_layers = 5;
        peptide.model_dim = 320;
        peptide.num_attention_heads = 8;
        peptide.transformer_ff_dim = 1280;
        peptide.transformer_layers = 8;
        peptide.dropout = 0.05;
        peptide.contrastive_dim = 128;
        peptide.ms2_output_activation = FoundationMs2OutputActivation::SoftplusV0138;
        peptide.ccs_context_mode = FoundationCcsContextMode::NeutralMassCharge;
        peptide.ccs_physics_baseline = None;

        let mut inverse = FoundationDiffusionConfig::default();
        inverse.max_tokens = 80;
        inverse.model_dim = 320;
        inverse.num_attention_heads = 8;
        inverse.feed_forward_dim = 1280;
        inverse.spectrum_layers = 6;
        inverse.decoder_layers = 6;
        inverse.dropout = 0.05;

        Self {
            peptide,
            peptide_backbone: FoundationPeptideBackbone::ResiduePairTaskTokens,
            specialists: FoundationSpecialistConfig::default(),
            auxiliary_supervision_heads: true,
            inverse,
            rt_objective: RetentionTimeObjective::IntrinsicAndObserved,
        }
    }
}

impl FoundationModelConfig {
    /// Whether weights saved under `saved` may warm-start a model built from `self`.
    ///
    /// The architectures must match exactly, except for `peptide.charge_invariant_rt`: that
    /// flag only changes the attention mask and the RT specialist context, not any parameter,
    /// so a historical checkpoint can warm-start a charge-invariant retrain. An unset pair
    /// width equals its explicit historical default (`pair_dim: 128`, `pair_ff_dim: 512`).
    pub fn warm_start_compatible_with(&self, saved: &Self) -> bool {
        let mut saved = saved.clone();
        let mut current = self.clone();
        saved.peptide.charge_invariant_rt = self.peptide.charge_invariant_rt;
        saved.peptide.acquisition_invariant_ccs = self.peptide.acquisition_invariant_ccs;
        for peptide in [&mut saved.peptide, &mut current.peptide] {
            peptide.pair_dim = Some(peptide.pair_dim());
            peptide.pair_ff_dim = Some(peptide.pair_ff_dim());
        }
        saved == current
    }

    pub fn validate(&self) -> Result<()> {
        self.peptide.validate().map_err(anyhow::Error::msg)?;
        self.inverse.validate().map_err(anyhow::Error::msg)?;
        if self.peptide.instrument_vocab_size == 0 {
            anyhow::bail!("foundation instrument vocabulary must be non-zero");
        }
        if self.peptide.charge_invariant_rt
            && self.peptide_backbone != FoundationPeptideBackbone::ResiduePairTaskTokens
        {
            anyhow::bail!(
                "peptide.charge_invariant_rt is implemented only for the residue_pair_task_tokens backbone"
            );
        }
        if self.peptide.acquisition_invariant_ccs
            && self.peptide_backbone != FoundationPeptideBackbone::ResiduePairTaskTokens
        {
            anyhow::bail!(
                "peptide.acquisition_invariant_ccs is implemented only for the residue_pair_task_tokens backbone"
            );
        }
        Ok(())
    }
}

/// Serializable checkpoint metadata required for inference.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FoundationCheckpointMetadata {
    pub schema: String,
    pub model: FoundationModelConfig,
    pub target_normalization: FoundationTargetNormalizationConfig,
    pub completed_epochs: usize,
    pub best_validation_loss: Option<f64>,
    pub corpus_fingerprint: Option<String>,
    pub benchmark_fingerprint: Option<String>,
    #[serde(default)]
    pub instrument_names: Vec<String>,
}

/// Counts for a partial teacher warm start.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FoundationCompatibleWarmStartReport {
    pub loaded_variables: usize,
    pub missing_student_variables: usize,
    pub shape_mismatches: usize,
    pub ignored_teacher_variables: usize,
}

impl FoundationCheckpointMetadata {
    pub fn new(
        model: FoundationModelConfig,
        target_normalization: FoundationTargetNormalizationConfig,
        instrument_names: Vec<String>,
    ) -> Self {
        Self {
            schema: CHECKPOINT_SCHEMA.to_string(),
            model,
            target_normalization,
            completed_epochs: 0,
            best_validation_loss: None,
            corpus_fingerprint: None,
            benchmark_fingerprint: None,
            instrument_names,
        }
    }

    fn validate(&self) -> Result<()> {
        if self.schema != CHECKPOINT_SCHEMA {
            anyhow::bail!(
                "unsupported foundation checkpoint schema {:?}; expected {:?}",
                self.schema,
                CHECKPOINT_SCHEMA
            );
        }
        self.model.validate()?;
        self.target_normalization.validate()?;
        if self.instrument_names.len() > self.model.peptide.instrument_vocab_size {
            anyhow::bail!(
                "foundation checkpoint has {} instrument names but vocabulary size is {}",
                self.instrument_names.len(),
                self.model.peptide.instrument_vocab_size
            );
        }
        Ok(())
    }
}

/// Pooled per-record representations returned by [`FoundationModel::record_embeddings`].
#[derive(Debug, Clone)]
pub struct FoundationRecordEmbeddings {
    /// Shared peptide embedding: the global token (pair backbone) or residue mean.
    pub peptide: Vec<Vec<f32>>,
    /// RT, CCS and MS2 task tokens, in that order (pair/task-token backbone only).
    pub task_tokens: Option<[Vec<Vec<f32>>; 3]>,
}

/// Per-record forward and inverse inference result.
#[derive(Debug, Clone)]
pub struct FoundationRecordPrediction {
    pub properties: PredictionOutput,
    /// Teacher-forced mean spectrum->peptide next-token NLL when a spectrum exists.
    pub inverse_mean_nll: Option<f32>,
    /// Greedy free generation from the observed spectrum when decoding succeeds.
    pub generated_peptidoform: Option<PeptidoformInput>,
}

/// Intermediate native representation used to diagnose ONNX parity for the production pair encoder.
#[cfg(feature = "onnx-export")]
#[doc(hidden)]
pub struct FoundationEncoderParitySnapshot {
    /// Canonical v3 input tensors. Keeping these in the snapshot makes fixtures
    /// self-describing and prevents missing context from being confused with zero.
    pub atom_features: Tensor,
    pub adjacency: Tensor,
    pub atom_mask: Tensor,
    pub residue_ids: Tensor,
    pub residue_mask: Tensor,
    pub charge: Tensor,
    pub charge_present: Tensor,
    pub precursor_mz: Tensor,
    pub precursor_mz_present: Tensor,
    pub nce: Tensor,
    pub nce_present: Tensor,
    pub instrument_ids: Tensor,
    pub instrument_present: Tensor,
    pub chemistry_targets: Tensor,
    pub graph_residue: Tensor,
    pub raw_residue: Tensor,
    pub residue_pre_norm: Tensor,
    pub residue_inputs: Tensor,
    pub contextual_task_tokens: Tensor,
    pub pair_initial: Tensor,
    pub pair_left_rows: Tensor,
    pub pair_right_rows: Tensor,
    pub chemistry_left_rows: Tensor,
    pub chemistry_right_rows: Tensor,
    pub relative_projection: Tensor,
    pub hidden_after_interaction_0: Tensor,
    pub pair_after_interaction_0: Tensor,
    pub hidden_after_interaction_1: Tensor,
    pub pair_after_interaction_1: Tensor,
    pub attention_0: Tensor,
    pub hidden_after_attention_0: Tensor,
    pub pair_after_update_0: Tensor,
    pub pair_after_transition_0: Tensor,
    pub hidden_after_residue_transition_0: Tensor,
    pub normalized_hidden_0: Tensor,
    pub normalized_pair_0: Tensor,
    pub normalized_hidden: Tensor,
    pub rt_embedding: Tensor,
    pub ccs_embedding: Tensor,
    pub ms2_embedding: Tensor,
    pub global_embedding: Tensor,
    pub residue_embeddings: Tensor,
    pub pair_embeddings: Tensor,
}

///
/// The peptide and spectrum branches do not share raw weights; they share a
/// learned representation space through the alignment projection/loss. This is
/// intentional: the two modalities need different input encoders while still
/// being forced to describe the same peptidoform identity.
enum FoundationPeptideModel {
    ResidueTransformer(PeptideFoundationMultiTaskModel),
    ResiduePairTaskTokens(PairTaskPeptideModel),
}

impl FoundationPeptideModel {
    fn forward_t(
        &self,
        batch: &super::featurize::FoundationBatch,
        context: &PrecursorContextBatch,
        train: bool,
    ) -> candle_core::Result<FoundationMultiTaskOutput> {
        match self {
            Self::ResidueTransformer(model) => model.forward_t(batch, context, train),
            Self::ResiduePairTaskTokens(model) => model.forward_t(batch, context, train),
        }
    }

    fn forward_with_auxiliaries_t(
        &self,
        batch: &super::featurize::FoundationBatch,
        context: &PrecursorContextBatch,
        train: bool,
    ) -> candle_core::Result<(
        FoundationMultiTaskOutput,
        Option<PairTaskAuxiliaryPredictions>,
    )> {
        match self {
            Self::ResidueTransformer(model) => Ok((model.forward_t(batch, context, train)?, None)),
            Self::ResiduePairTaskTokens(model) => {
                model.forward_with_auxiliaries_t(batch, context, train)
            }
        }
    }
}

/// Inference-time decoding policy for the inverse (spectrum -> peptide) task.
///
/// Defaults reproduce the historical single-path greedy decoder exactly
/// (`beam_width == 1`, no mass gate, no minimum length), so deserializing an
/// older config or omitting the field leaves generation unchanged. Enabling a
/// wider beam and/or the precursor-mass gate trades compute for candidates that
/// respect the observed precursor mass and resist the greedy early-EOS collapse.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct FoundationInverseDecodeConfig {
    /// Number of hypotheses kept per step. `1` is greedy.
    pub beam_width: usize,
    /// Prune/finish beams by the observed precursor neutral mass. Requires the
    /// record to carry both `precursor_mz` and `charge`; otherwise ignored.
    pub enforce_precursor_mass: bool,
    /// Precursor neutral-mass tolerance in Da. `<= 0` falls back to the inverse
    /// model's `precursor_mass_tolerance_da`.
    pub mass_tolerance_da: f64,
    /// Forbid EOS before this many residues (anti early-EOS). The grammar always
    /// requires at least one residue regardless of this value.
    pub min_residues: usize,
    /// Exponent for length-normalized ranking of finished candidates
    /// (`log_prob / residues^power`). `1.0` fully normalizes; `0.0` disables.
    pub length_normalization_power: f64,
    /// Maximum number of finished candidates to collect before stopping.
    pub max_candidates: usize,
}

impl Default for FoundationInverseDecodeConfig {
    fn default() -> Self {
        Self {
            beam_width: 1,
            enforce_precursor_mass: false,
            mass_tolerance_da: 0.0,
            min_residues: 0,
            length_normalization_power: 1.0,
            max_candidates: 16,
        }
    }
}

impl FoundationInverseDecodeConfig {
    /// Whether this policy is the historical greedy single path.
    fn is_greedy(&self) -> bool {
        self.beam_width <= 1 && !self.enforce_precursor_mass && self.min_residues == 0
    }
}

pub struct FoundationModel {
    config: FoundationModelConfig,
    device: Device,
    variables: VarMap,
    peptide: FoundationPeptideModel,
    inverse: PeptideSpectrumCausalModel,
    spectrum_alignment: Linear,
    peptide_collator: FoundationCollator,
    causal_collator: super::causal::FoundationCausalCollator,
    spectrum_collator: FoundationSpectrumCollator,
    normalization: FoundationTargetNormalizationConfig,
    instrument_names: Vec<String>,
    inverse_decode: FoundationInverseDecodeConfig,
}

impl FoundationModel {
    /// Randomly initialize the complete trainable model.
    pub fn new(
        config: FoundationModelConfig,
        normalization: FoundationTargetNormalizationConfig,
        instrument_names: Vec<String>,
        device: Device,
    ) -> Result<Self> {
        config.validate()?;
        normalization.validate()?;
        // A legacy native-unit CCS prior is standardized using its own TRAIN
        // statistics inside the peptide encoder. The production loss and
        // inference paths use the separately resolved CCS normalization. When
        // both are active, these spaces must agree or the prior/residual sum
        // silently targets the wrong physical scale.
        if let Some(baseline) = &config.peptide.ccs_physics_baseline {
            if normalization.ccs.is_active() {
                let mean = normalization.ccs.mean.unwrap();
                let std = normalization.ccs.standard_deviation.unwrap();
                let near = |left: f64, right: f64| {
                    (left - right).abs() <= 1e-6 * left.abs().max(right.abs()).max(1.0)
                };
                if !near(baseline.target_mean_native, mean)
                    || !near(baseline.target_std_native, std)
                {
                    anyhow::bail!(
                        "CCS physics baseline target-space statistics do not match CCS normalization (baseline mean={} std={}; normalization mean={} std={})",
                        baseline.target_mean_native,
                        baseline.target_std_native,
                        mean,
                        std
                    );
                }
            }
        }
        if instrument_names.len() > config.peptide.instrument_vocab_size {
            anyhow::bail!(
                "foundation instrument vocabulary has {} names but model capacity is {}",
                instrument_names.len(),
                config.peptide.instrument_vocab_size
            );
        }
        let variables = VarMap::new();
        let vb = VarBuilder::from_varmap(&variables, DType::F32, &device);
        let peptide = match config.peptide_backbone {
            FoundationPeptideBackbone::ResidueTransformer => {
                FoundationPeptideModel::ResidueTransformer(PeptideFoundationMultiTaskModel::new(
                    config.peptide.clone(),
                    vb.pp("peptide"),
                )?)
            }
            FoundationPeptideBackbone::ResiduePairTaskTokens => {
                FoundationPeptideModel::ResiduePairTaskTokens(PairTaskPeptideModel::new(
                    config.peptide.clone(),
                    config.specialists,
                    config.auxiliary_supervision_heads,
                    vb.pp("peptide"),
                )?)
            }
        };
        let inverse =
            PeptideSpectrumCausalModel::new_open_ptm(config.inverse.clone(), vb.pp("inverse"))?;
        let spectrum_alignment = nn::linear(
            config.inverse.model_dim,
            config.peptide.contrastive_dim,
            vb.pp("alignment.spectrum"),
        )?;
        let peptide_collator = FoundationCollator::new(
            config.peptide.clone(),
            FoundationCollatorConfig {
                retention_time_objective: config.rt_objective,
                corruption: no_corruption(),
            },
        )?;
        let causal_collator =
            super::causal::FoundationCausalCollator::new_open_ptm(config.inverse.clone())?;
        let spectrum_collator = FoundationSpectrumCollator::new(config.inverse.spectrum.clone())?;
        Ok(Self {
            config,
            device,
            variables,
            peptide,
            inverse,
            spectrum_alignment,
            peptide_collator,
            causal_collator,
            spectrum_collator,
            normalization,
            instrument_names,
            inverse_decode: FoundationInverseDecodeConfig::default(),
        })
    }

    /// Override the inverse decoding policy (greedy by default).
    pub fn set_inverse_decode(&mut self, decode: FoundationInverseDecodeConfig) {
        self.inverse_decode = decode;
    }

    /// Current inverse decoding policy.
    pub fn inverse_decode(&self) -> &FoundationInverseDecodeConfig {
        &self.inverse_decode
    }

    /// Load one end-to-end checkpoint directory.
    pub fn load(checkpoint: impl AsRef<Path>, device: Device) -> Result<Self> {
        let checkpoint = checkpoint.as_ref();
        let metadata = read_metadata(checkpoint)?;
        let mut model = Self::new(
            metadata.model.clone(),
            metadata.target_normalization,
            metadata.instrument_names,
            device,
        )?;
        model
            .variables
            .load(checkpoint.join("model.safetensors"))
            .with_context(|| format!("load foundation weights from {}", checkpoint.display()))?;
        Ok(model)
    }

    pub fn config(&self) -> &FoundationModelConfig {
        &self.config
    }

    pub fn target_normalization(&self) -> FoundationTargetNormalizationConfig {
        self.normalization
    }

    pub fn instrument_names(&self) -> &[String] {
        &self.instrument_names
    }

    /// Resolve an instrument name (case-insensitive) to the id the model should embed. With a
    /// structured acquisition context, a bare instrument name maps to its default-activation
    /// context, matching how training records without reported activation were labelled.
    pub fn instrument_id_for_name(&self, name: &str) -> Option<u32> {
        let id = self
            .instrument_names
            .iter()
            .position(|known| known.eq_ignore_ascii_case(name))? as u32;
        Some(match &self.config.peptide.instrument_context {
            Some(spec) => spec.inference_id(id),
            None => id,
        })
    }

    /// Return the deployment manifest owned by this model instance.
    ///
    /// The manifest records that `rt`/`ccs` are emitted train-standardized and carries the
    /// checkpoint's RT/CCS mean and standard deviation. Fails closed when either is missing.
    #[cfg(feature = "onnx-export")]
    pub fn export_manifest(&self) -> Result<FoundationExportManifest> {
        FoundationExportManifest::for_checkpoint(&FoundationCheckpointMetadata::new(
            self.config.clone(),
            self.normalization,
            self.instrument_names.clone(),
        ))
    }

    /// Export the model-owned forward boundary using the canonical model metadata.
    ///
    /// This method is intentionally feature-gated and does not alter native Candle inference.
    /// It validates the model configuration before delegating to the explicit composition gate.
    /// Until every checkpoint-backed encoder and specialist path is composable, that gate returns
    /// a checked error rather than producing a graph with fake identities or placeholder weights.
    #[cfg(feature = "onnx-export")]
    pub fn export_forward_onnx(
        &self,
        initializers: &FoundationExportInitializers,
    ) -> candle_onnx_export::Result<candle_onnx_export::OnnxGraph> {
        let metadata = FoundationCheckpointMetadata::new(
            self.config.clone(),
            self.normalization,
            self.instrument_names.clone(),
        );
        let manifest = FoundationExportManifest::for_model(&self.config);
        manifest
            .validate_against(&metadata)
            .map_err(|error| candle_onnx_export::Error::InvalidGraph(error.to_string()))?;
        self.export_forward(FoundationExportContext::new(&metadata, initializers))
    }

    /// Export RT, CCS, and MS2 from an explicit checkpoint tensor table.
    ///
    /// Unlike the legacy initializer-only hook, this path owns the complete checkpoint-backed
    /// graph contract. It is the deployment entry point for callers that load safetensors
    /// independently of the native VarMap.
    #[cfg(feature = "onnx-export")]
    pub fn export_forward_onnx_with_tensors(
        &self,
        tensors: &FoundationTensorTable,
    ) -> candle_onnx_export::Result<candle_onnx_export::OnnxGraph> {
        let metadata = FoundationCheckpointMetadata::new(
            self.config.clone(),
            self.normalization,
            self.instrument_names.clone(),
        );
        self.export_manifest()
            .and_then(|manifest| manifest.validate_against(&metadata))
            .map_err(|error| candle_onnx_export::Error::InvalidGraph(error.to_string()))?;
        if let Some(spec) = &self.config.peptide.instrument_context {
            let folded = tensors
                .with_folded_instrument_context(spec)
                .map_err(|error| candle_onnx_export::Error::InvalidGraph(error.to_string()))?;
            return build_foundation_forward_graph_from_tensors(&metadata, &folded);
        }
        build_foundation_forward_graph_from_tensors(&metadata, tensors)
    }

    /// Export directly from the weights already owned by this model instance.
    ///
    /// Native VarMap names carry the model-owned `peptide` and `encoder` scopes. The exporter
    /// receives the same tensors under the checkpoint namespaces used by its graph builders,
    /// with no aliases or synthetic values introduced.
    #[cfg(feature = "onnx-export")]
    pub fn export_forward_onnx_from_weights(
        &self,
    ) -> candle_onnx_export::Result<candle_onnx_export::OnnxGraph> {
        let data = self.variables.data().lock().map_err(|_| {
            candle_onnx_export::Error::InvalidGraph("foundation VarMap lock poisoned".into())
        })?;
        let tensors = data
            .iter()
            .filter_map(|(name, variable)| {
                Some((
                    native_checkpoint_export_name(name)?,
                    variable.as_tensor().clone(),
                ))
            })
            .collect::<HashMap<_, _>>();
        self.export_forward_onnx_with_tensors(&FoundationTensorTable::from_tensors(tensors))
    }

    /// Save the checkpoint-backed RT, CCS, and MS2 graph as an embedded-weight ONNX artifact.
    #[cfg(feature = "onnx-export")]
    pub fn save_forward_onnx_from_weights<P: AsRef<Path>>(
        &self,
        path: P,
    ) -> candle_onnx_export::Result<()> {
        let graph = self.export_forward_onnx_from_weights()?;
        graph.save(path, ExportOptions::default())
    }

    ///
    /// This validates that the requested export context describes this exact model instance. The
    /// full forward exporter still retains its explicit InvalidGraph gate until a graph-splice
    /// implementation can consume this boundary and lower the checkpoint-backed encoder.
    #[cfg(feature = "onnx-export")]
    pub fn encoder_export_boundary(
        &self,
        context: &FoundationExportContext<'_>,
    ) -> candle_onnx_export::Result<FoundationEncoderExportBoundary> {
        let metadata = context.metadata;
        if metadata.model != self.config
            || metadata.target_normalization != self.normalization
            || metadata.instrument_names != self.instrument_names
        {
            return Err(candle_onnx_export::Error::InvalidGraph(
                "Foundation encoder export context does not match the model instance".into(),
            ));
        }
        let FoundationPeptideModel::ResiduePairTaskTokens(model) = &self.peptide else {
            return Err(candle_onnx_export::Error::InvalidGraph(
                "Foundation encoder export boundary requires the production pair/task-token backbone".into(),
            ));
        };
        let boundary = model.encoder_export_boundary();
        let manifest = FoundationExportManifest::for_model(&self.config);
        let input_names: [String; 13] =
            manifest
                .input_names
                .try_into()
                .map_err(|names: Vec<String>| {
                    candle_onnx_export::Error::InvalidGraph(format!(
                        "Foundation export manifest has {} inputs, expected 13",
                        names.len()
                    ))
                })?;
        Ok(FoundationEncoderExportBoundary {
            input_names,
            model_dim: boundary.model_dim,
            graph_hidden_dim: boundary.graph_hidden_dim,
            pair_dim: boundary.pair_dim,
            pair_ff_dim: boundary.pair_ff_dim,
            residue_ff_dim: boundary.residue_ff_dim,
            sequence_len: boundary.sequence_len,
            graph_layers: boundary.graph_layers,
            interaction_layers: boundary.interaction_layers,
            checkpoint_prefix: boundary.checkpoint_prefix.to_owned(),
        })
    }

    /// Ask the native production encoder to append only exact checkpoint-backed nodes.
    ///
    /// The hook is intentionally model-owned. Until the private encoder layers have a complete
    /// lowering, it returns a checked error without mutating the destination graph. The complete
    /// forward exporter remains separately gated by `InvalidGraph`.
    #[cfg(feature = "onnx-export")]
    pub fn emit_encoder_onnx(
        &self,
        graph: &mut candle_onnx_export::OnnxGraph,
        context: &FoundationExportContext<'_>,
        tensors: &FoundationTensorTable,
    ) -> candle_onnx_export::Result<FoundationEncoderExportOutputs> {
        let _ = self.encoder_export_boundary(context)?;
        let FoundationPeptideModel::ResiduePairTaskTokens(model) = &self.peptide else {
            return Err(candle_onnx_export::Error::InvalidGraph(
                "Foundation encoder graph emission requires the production pair/task-token backbone".into(),
            ));
        };
        model.emit_encoder_graph(graph, context, tensors)
    }

    /// Pooled representations for embedding analysis, one row per record.
    ///
    /// The pair/task-token backbone returns its global token plus the RT, CCS and MS2 task
    /// tokens. Precursor context (charge, m/z, NCE, instrument) enters the CCS and MS2 tokens
    /// and, unless `charge_invariant_rt` isolates them, can reach every token through attention.
    /// The residue-transformer backbone returns its residue-mean embedding and no task tokens.
    pub fn record_embeddings(
        &self,
        records: &[FoundationTrainingRecord],
    ) -> Result<FoundationRecordEmbeddings> {
        if records.is_empty() {
            anyhow::bail!("foundation record embeddings require at least one record");
        }
        let batch = self.peptide_collator.collate(records, &self.device, 0)?;
        match &self.peptide {
            FoundationPeptideModel::ResiduePairTaskTokens(model) => {
                let (rt, ccs, ms2, peptide, _, _) =
                    model.forward_representation_t(&batch.input, &batch.context, false)?;
                Ok(FoundationRecordEmbeddings {
                    peptide: peptide.to_dtype(DType::F32)?.to_vec2()?,
                    task_tokens: Some([
                        rt.to_dtype(DType::F32)?.to_vec2()?,
                        ccs.to_dtype(DType::F32)?.to_vec2()?,
                        ms2.to_dtype(DType::F32)?.to_vec2()?,
                    ]),
                })
            }
            FoundationPeptideModel::ResidueTransformer(_) => {
                let output = self.forward_properties_t(&batch.input, &batch.context, false)?;
                Ok(FoundationRecordEmbeddings {
                    peptide: output
                        .foundation
                        .peptide_embedding
                        .to_dtype(DType::F32)?
                        .to_vec2()?,
                    task_tokens: None,
                })
            }
        }
    }

    /// Every learned instrument embedding table (`[instrument_vocab_size, dim]`), by variable
    /// name in sorted order. Row `i` belongs to `instrument_names()[i]`. Structured
    /// instrument-context tables are returned as complete per-context embeddings (residual plus
    /// component factors, no inference aliasing); component tables are not listed separately.
    pub fn instrument_embedding_tables(&self) -> Result<Vec<(String, Vec<Vec<f32>>)>> {
        let data = self
            .variables
            .data()
            .lock()
            .map_err(|_| anyhow::anyhow!("foundation variable map lock poisoned"))?;
        let mut tensors: std::collections::HashMap<String, Tensor> = data
            .iter()
            .filter(|(name, var)| name.contains("instrument") && var.as_tensor().rank() == 2)
            .map(|(name, var)| (name.clone(), var.as_tensor().clone()))
            .collect();
        drop(data);
        if let Some(spec) = &self.config.peptide.instrument_context {
            crate::foundation::layers::fold_instrument_context_tensors(&mut tensors, spec, false)?;
        }
        let mut tables = tensors
            .into_iter()
            .map(|(name, tensor)| Ok((name, tensor.to_dtype(DType::F32)?.to_vec2::<f32>()?)))
            .collect::<Result<Vec<_>>>()?;
        tables.sort_by(|left, right| left.0.cmp(&right.0));
        Ok(tables)
    }

    pub(crate) fn varmap(&self) -> &VarMap {
        &self.variables
    }

    pub(crate) fn trainable_variables(&self) -> Vec<Var> {
        self.variables
            .data()
            .lock()
            .expect("foundation VarMap lock poisoned")
            .values()
            .cloned()
            .collect()
    }

    /// Select trainable variables by stable production namespace prefixes.
    /// This supports staged curriculum updates without creating separate model
    /// instances or historical version-specific optimizers.
    pub(crate) fn trainable_variables_with_prefixes(&self, prefixes: &[&str]) -> Vec<Var> {
        self.variables
            .data()
            .lock()
            .expect("foundation VarMap lock poisoned")
            .iter()
            .filter(|(name, _)| prefixes.iter().any(|prefix| name.starts_with(prefix)))
            .map(|(_, var)| var.clone())
            .collect()
    }

    pub(crate) fn load_weights(&mut self, checkpoint: impl AsRef<Path>) -> Result<()> {
        let checkpoint = checkpoint.as_ref();
        if !checkpoint.is_dir() {
            anyhow::bail!(
                "foundation warm start requires a checkpoint directory containing metadata.yaml and model.safetensors: {}",
                checkpoint.display()
            );
        }
        let metadata = read_metadata(checkpoint)?;
        if !self.config.warm_start_compatible_with(&metadata.model) {
            anyhow::bail!("foundation warm-start architecture does not match the current model");
        }
        if metadata.model.peptide.charge_invariant_rt != self.config.peptide.charge_invariant_rt {
            eprintln!(
                "foundation_warm_start charge_invariant_rt checkpoint={} model={}: parameters are shared, forward semantics differ until retrained",
                metadata.model.peptide.charge_invariant_rt, self.config.peptide.charge_invariant_rt
            );
        }
        if metadata.instrument_names != self.instrument_names {
            anyhow::bail!(
                "foundation warm-start instrument vocabulary does not match the current corpus"
            );
        }
        ensure_warm_start_target_space(metadata.target_normalization, self.normalization)?;
        let model_path = checkpoint.join("model.safetensors");
        self.variables
            .load(&model_path)
            .with_context(|| format!("load foundation initialization {}", model_path.display()))?;
        Ok(())
    }

    /// Load shape-compatible teacher tensors into a smaller student.
    ///
    /// The student keeps its own architecture. Teacher-only layers and tensors with
    /// different shapes are skipped. This supports layer dropping while retaining
    /// teacher weights for all shared components, including the inverse decoder.
    pub(crate) fn load_compatible_weights(
        &mut self,
        checkpoint: impl AsRef<Path>,
    ) -> Result<FoundationCompatibleWarmStartReport> {
        let checkpoint = checkpoint.as_ref();
        if !checkpoint.is_dir() {
            anyhow::bail!(
                "foundation compatible warm start requires a checkpoint directory: {}",
                checkpoint.display()
            );
        }
        let metadata = read_metadata(checkpoint)?;
        if metadata.instrument_names != self.instrument_names {
            anyhow::bail!(
                "foundation compatible warm-start instrument vocabulary does not match the current corpus"
            );
        }
        ensure_warm_start_target_space(metadata.target_normalization, self.normalization)?;
        let model_path = checkpoint.join("model.safetensors");
        let checkpoint_tensors = candle_core::safetensors::load(&model_path, &self.device)
            .with_context(|| format!("load foundation teacher weights {}", model_path.display()))?;
        let data = self
            .variables
            .data()
            .lock()
            .map_err(|_| candle_core::Error::Msg("foundation VarMap lock poisoned".into()))?;
        let current_names: HashSet<String> = data.keys().cloned().collect();
        // Instrument tables are only interchangeable when both models factorize the same contexts
        // the same way (component ids, cardinalities and parents); otherwise a factor row would be
        // read under a different meaning, so those tensors keep their initialization.
        let instrument_compatible =
            metadata.model.peptide.instrument_context == self.config.peptide.instrument_context;
        let mut report = FoundationCompatibleWarmStartReport {
            loaded_variables: 0,
            missing_student_variables: 0,
            shape_mismatches: 0,
            ignored_teacher_variables: 0,
        };
        for (name, variable) in data.iter() {
            let Some(tensor) = checkpoint_tensors.get(name) else {
                report.missing_student_variables += 1;
                continue;
            };
            if variable.as_tensor().dims() != tensor.dims()
                || (!instrument_compatible && name.contains("instrument"))
            {
                report.shape_mismatches += 1;
                continue;
            }
            variable.set(tensor)?;
            report.loaded_variables += 1;
        }
        report.ignored_teacher_variables = checkpoint_tensors
            .keys()
            .filter(|name| !current_names.contains(*name))
            .count();
        Ok(report)
    }

    /// Writes go to temporary names and are renamed into place, `metadata.yaml` last (any stale
    /// one is removed first), so a nonempty `metadata.yaml` marks a fully published checkpoint.
    pub(crate) fn save_checkpoint(
        &self,
        checkpoint: impl AsRef<Path>,
        metadata: &FoundationCheckpointMetadata,
    ) -> Result<()> {
        let checkpoint = checkpoint.as_ref();
        fs::create_dir_all(checkpoint)
            .with_context(|| format!("create foundation checkpoint {}", checkpoint.display()))?;
        let metadata_path = checkpoint.join("metadata.yaml");
        match fs::remove_file(&metadata_path) {
            Err(error) if error.kind() != std::io::ErrorKind::NotFound => {
                return Err(error).with_context(|| {
                    format!("unpublish foundation checkpoint {}", checkpoint.display())
                });
            }
            _ => {}
        }
        let weights_tmp = checkpoint.join("model.safetensors.partial");
        self.variables
            .save(&weights_tmp)
            .with_context(|| format!("save foundation weights to {}", checkpoint.display()))?;
        fs::rename(&weights_tmp, checkpoint.join("model.safetensors"))
            .with_context(|| format!("publish foundation weights in {}", checkpoint.display()))?;
        let metadata_tmp = checkpoint.join("metadata.yaml.partial");
        fs::write(&metadata_tmp, serde_yaml::to_string(metadata)?)
            .with_context(|| format!("save foundation metadata to {}", checkpoint.display()))?;
        fs::rename(&metadata_tmp, &metadata_path)
            .with_context(|| format!("publish foundation metadata in {}", checkpoint.display()))?;
        Ok(())
    }

    pub(crate) fn forward_properties_t(
        &self,
        batch: &super::featurize::FoundationBatch,
        context: &PrecursorContextBatch,
        train: bool,
    ) -> candle_core::Result<FoundationMultiTaskOutput> {
        self.peptide.forward_t(batch, context, train)
    }

    pub(crate) fn forward_properties_with_auxiliaries_t(
        &self,
        batch: &super::featurize::FoundationBatch,
        context: &PrecursorContextBatch,
        train: bool,
    ) -> candle_core::Result<(
        FoundationMultiTaskOutput,
        Option<PairTaskAuxiliaryPredictions>,
    )> {
        self.peptide
            .forward_with_auxiliaries_t(batch, context, train)
    }

    pub(crate) fn inverse_forward_t(
        &self,
        batch: &FoundationCausalBatch,
        spectrum: &FoundationSpectrumBatch,
        precursor: &PrecursorContextBatch,
        train: bool,
    ) -> candle_core::Result<FoundationCausalOutput> {
        self.inverse
            .forward_t(&batch.input, spectrum, precursor, train)
    }

    /// Scheduled-sampling forward for the inverse decoder.
    ///
    /// Given the teacher-forced `teacher_output`, replaces a fraction
    /// (`substitution_probability`) of ground-truth prefix residues with the
    /// decoder's own argmax prediction from the previous step, then re-runs the
    /// decoder on the perturbed prefix. Only residue positions whose true and
    /// predicted tokens are both residues are swapped, so the open-PTM sidecar
    /// and terminal grammar stay valid. Substitution is deterministic given
    /// `seed`. The returned logits are what the token loss is computed against.
    pub(crate) fn inverse_scheduled_sampling_forward(
        &self,
        batch: &FoundationCausalBatch,
        spectrum: &FoundationSpectrumBatch,
        precursor: &PrecursorContextBatch,
        teacher_output: &FoundationCausalOutput,
        substitution_probability: f64,
        seed: u64,
    ) -> candle_core::Result<FoundationCausalOutput> {
        let logits = teacher_output.token_logits.to_vec3::<f32>()?;
        let true_tokens = batch.input.input_tokens.to_vec2::<u32>()?;
        let rows = true_tokens.len();
        let width = true_tokens.first().map_or(0, Vec::len);
        let mut mixed = true_tokens.clone();
        // Deterministic xorshift64* stream so a given (seed, batch) is reproducible.
        let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
        let mut next_unit = || -> f64 {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            let draw = state.wrapping_mul(0x2545_F491_4F6C_DD1D);
            ((draw >> 11) as f64) / ((1u64 << 53) as f64)
        };
        for row in 0..rows {
            // Prefix position 0 is the START placeholder; positions >=1 hold the
            // previous target, predicted by logits at the preceding step.
            for position in 1..width {
                if next_unit() >= substitution_probability {
                    continue;
                }
                let true_token = true_tokens[row][position];
                if foundation_diffusion_token_residue(true_token).is_none() {
                    continue;
                }
                let step = &logits[row][position - 1];
                let predicted = step
                    .iter()
                    .enumerate()
                    .max_by(|left, right| left.1.total_cmp(right.1))
                    .map_or(true_token, |(index, _)| index as u32);
                if foundation_diffusion_token_residue(predicted).is_some() {
                    mixed[row][position] = predicted;
                }
            }
        }
        let flat: Vec<u32> = mixed.into_iter().flatten().collect();
        let mixed_tokens = Tensor::from_vec(flat, (rows, width), &self.device)?.to_dtype(DType::U32)?;
        let mixed_input = FoundationCausalInputBatch {
            input_tokens: mixed_tokens,
            token_mask: batch.input.token_mask.clone(),
            modification_features: batch.input.modification_features.clone(),
        };
        self.inverse.forward_t(&mixed_input, spectrum, precursor, true)
    }

    pub(crate) fn inverse_mass_loss(
        &self,
        output: &FoundationCausalOutput,
        batch: &FoundationCausalBatch,
    ) -> candle_core::Result<Tensor> {
        self.inverse.open_ptm_mass_loss(output, batch)
    }

    pub(crate) fn project_spectrum(&self, embedding: &Tensor) -> candle_core::Result<Tensor> {
        self.spectrum_alignment.forward(embedding)
    }

    pub(crate) fn causal_collator(&self) -> &super::causal::FoundationCausalCollator {
        &self.causal_collator
    }

    pub(crate) fn spectrum_collator(&self) -> &FoundationSpectrumCollator {
        &self.spectrum_collator
    }

    pub(crate) fn peptide_collator(&self) -> &FoundationCollator {
        &self.peptide_collator
    }

    /// Return the native production pair-encoder representation for parity diagnostics.
    #[cfg(feature = "onnx-export")]
    #[doc(hidden)]
    pub fn encoder_parity_snapshot(
        &self,
        records: &[FoundationTrainingRecord],
    ) -> Result<FoundationEncoderParitySnapshot> {
        if records.is_empty() {
            anyhow::bail!("foundation parity snapshot requires at least one record");
        }
        let batch = self.peptide_collator.collate(records, &self.device, 0)?;
        let FoundationPeptideModel::ResiduePairTaskTokens(model) = &self.peptide else {
            anyhow::bail!(
                "foundation parity snapshot requires the production pair/task-token backbone"
            );
        };
        let (
            chemistry_targets,
            graph_residue,
            raw_residue,
            residue_pre_norm,
            residue_inputs,
            contextual_task_tokens,
            pair_initial,
            normalized_hidden,
            pair_embeddings,
            pair_left_rows,
            pair_right_rows,
            chemistry_left_rows,
            chemistry_right_rows,
            relative_projection,
            hidden_after_interaction_0,
            pair_after_interaction_0,
            hidden_after_interaction_1,
            pair_after_interaction_1,
            attention_0,
            hidden_after_attention_0,
            pair_after_update_0,
            pair_after_transition_0,
            hidden_after_residue_transition_0,
            normalized_hidden_0,
            normalized_pair_0,
        ) = model.forward_parity_intermediates_t(&batch.input, &batch.context, false)?;
        let rt_embedding = normalized_hidden
            .narrow(1, 0, 1)?
            .squeeze(1)?
            .contiguous()?;
        let ccs_embedding = normalized_hidden
            .narrow(1, 1, 1)?
            .squeeze(1)?
            .contiguous()?;
        let ms2_embedding = normalized_hidden
            .narrow(1, 2, 1)?
            .squeeze(1)?
            .contiguous()?;
        let global_embedding = normalized_hidden
            .narrow(1, 3, 1)?
            .squeeze(1)?
            .contiguous()?;
        let residue_embeddings = normalized_hidden
            .narrow(1, 4, normalized_hidden.dims3()?.1 - 4)?
            .contiguous()?;
        Ok(FoundationEncoderParitySnapshot {
            atom_features: batch.input.atom_features,
            adjacency: batch.input.adjacency,
            atom_mask: batch.input.atom_mask,
            residue_ids: batch.input.residue_ids,
            residue_mask: batch.input.residue_mask,
            charge: batch.context.charge,
            charge_present: batch.context.charge_present,
            precursor_mz: batch.context.precursor_mz,
            precursor_mz_present: batch.context.precursor_mz_present,
            nce: batch.context.nce,
            nce_present: batch.context.nce_present,
            instrument_ids: batch.context.instrument_ids,
            instrument_present: batch.context.instrument_present,
            chemistry_targets,
            graph_residue,
            raw_residue,
            residue_pre_norm,
            residue_inputs,
            contextual_task_tokens,
            pair_initial,
            pair_left_rows,
            pair_right_rows,
            chemistry_left_rows,
            chemistry_right_rows,
            relative_projection,
            hidden_after_interaction_0,
            pair_after_interaction_0,
            hidden_after_interaction_1,
            pair_after_interaction_1,
            attention_0,
            hidden_after_attention_0,
            pair_after_update_0,
            pair_after_transition_0,
            hidden_after_residue_transition_0,
            normalized_hidden_0,
            normalized_pair_0,
            normalized_hidden,
            rt_embedding,
            ccs_embedding,
            ms2_embedding,
            global_embedding,
            residue_embeddings,
            pair_embeddings,
        })
    }

    pub fn predict_records(
        &self,
        records: &[FoundationTrainingRecord],
    ) -> Result<Vec<PredictionOutput>> {
        if records.is_empty() {
            return Ok(Vec::new());
        }
        let mut batch = self.peptide_collator.collate(records, &self.device, 0)?;
        // ResidueTransformer is width-agnostic (masked attention/means, positions from 0):
        // run it over the batch's longest peptide, then pad MS2 back to the fixed width.
        let full = batch.input.residue_ids.dim(1)?;
        let width = records
            .iter()
            .map(|r| r.peptidoform.sequence.chars().count())
            .max()
            .unwrap_or(2)
            .clamp(2, full);
        let crop = matches!(
            self.config.peptide_backbone,
            FoundationPeptideBackbone::ResidueTransformer
        ) && width < full;
        if crop {
            let i = &mut batch.input;
            i.atom_features = i.atom_features.narrow(1, 0, width)?;
            i.adjacency = i.adjacency.narrow(1, 0, width)?;
            i.atom_mask = i.atom_mask.narrow(1, 0, width)?;
            i.residue_ids = i.residue_ids.narrow(1, 0, width)?;
            i.residue_mask = i.residue_mask.narrow(1, 0, width)?;
        }
        let mut output = self.forward_properties_t(&batch.input, &batch.context, false)?;
        if crop {
            let (b, c, ch) = output.ms2.dims3()?;
            let pad = Tensor::zeros(
                (b, full - 1 - c, ch),
                output.ms2.dtype(),
                output.ms2.device(),
            )?;
            output.ms2 = Tensor::cat(&[&output.ms2, &pad], 1)?;
        }
        outputs_to_predictions(&output, self.normalization, records.len())
    }

    /// Run the property heads directly on canonical v3 featurizer tensors, bypassing the
    /// record collator. Returns `(normalized rt, normalized ccs, ms2, denormalized predictions)`,
    /// where the normalized values are exactly what the exported ONNX graph emits.
    #[doc(hidden)]
    pub fn predict_tensor_batch(
        &self,
        batch: &redeem_foundation_featurizer::FoundationTensorBatch,
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<PredictionOutput>)> {
        batch.validate()?;
        let (b, l, a, f) = (
            batch.batch_size,
            batch.max_sequence_len,
            batch.max_atoms_per_residue,
            batch.atom_feature_dim,
        );
        let d = &self.device;
        let v = |x: &Vec<f32>, s: &[usize]| Tensor::from_vec(x.clone(), s, d);
        let input = super::featurize::FoundationBatch {
            atom_features: v(&batch.atom_features, &[b, l, a, f])?,
            adjacency: v(&batch.adjacency, &[b, l, a, a])?,
            atom_mask: v(&batch.atom_mask, &[b, l, a])?,
            residue_ids: Tensor::from_vec(batch.residue_ids.clone(), (b, l), d)?,
            residue_mask: v(&batch.residue_mask, &[b, l])?,
        };
        let context = PrecursorContextBatch {
            charge: v(&batch.charge, &[b])?,
            charge_present: v(&batch.charge_present, &[b])?,
            precursor_mz: v(&batch.precursor_mz, &[b])?,
            precursor_mz_present: v(&batch.precursor_mz_present, &[b])?,
            nce: v(&batch.nce, &[b])?,
            nce_present: v(&batch.nce_present, &[b])?,
            instrument_ids: Tensor::from_vec(batch.instrument_ids.clone(), b, d)?,
            instrument_present: v(&batch.instrument_present, &[b])?,
        };
        let output = self.forward_properties_t(&input, &context, false)?;
        let rt = output.rt.squeeze(1)?.to_vec1::<f32>()?;
        let ccs = output.ccs.squeeze(1)?.to_vec1::<f32>()?;
        let preds = outputs_to_predictions(&output, self.normalization, b)?;
        Ok((rt, ccs, preds))
    }

    /// Forward + inverse inference for materialized records.
    pub fn infer_records(
        &self,
        records: &[FoundationTrainingRecord],
    ) -> Result<Vec<FoundationRecordPrediction>> {
        let properties = self.predict_records(records)?;
        let mut results = Vec::with_capacity(records.len());
        for (record, properties) in records.iter().zip(properties) {
            let inverse_mean_nll = self.inverse_mean_nll(record)?;
            let generated_peptidoform =
                if FoundationSpectrum::from_training_record(record).is_some() {
                    self.generate_peptide(record).ok()
                } else {
                    None
                };
            results.push(FoundationRecordPrediction {
                properties,
                inverse_mean_nll,
                generated_peptidoform,
            });
        }
        Ok(results)
    }

    /// Teacher-forced inverse score for one known spectrum/peptidoform pair.
    pub fn inverse_mean_nll(&self, record: &FoundationTrainingRecord) -> Result<Option<f32>> {
        let Some(spectrum) = FoundationSpectrum::from_training_record(record) else {
            return Ok(None);
        };
        let causal = self
            .causal_collator
            .collate(&[record.peptidoform.clone()], &self.device)?;
        let spectrum = self.spectrum_collator.collate(&[spectrum], &self.device)?;
        let peptide =
            self.peptide_collator
                .collate(std::slice::from_ref(record), &self.device, 0)?;
        let output = self.inverse_forward_t(&causal, &spectrum, &peptide.context, false)?;
        let losses = foundation_causal_sequence_mean_nlls(&output, &causal)?;
        Ok(Some(losses.to_vec1::<f32>()?[0]))
    }

    /// Greedy free generation from an observed spectrum.
    ///
    /// This is intentionally the minimal production decoder. Search/reranking
    /// callers normally use teacher-forced candidate NLL; beam search should only
    /// be added if free-generation evaluation demonstrates that greedy decoding is
    /// the actual bottleneck.
    pub fn generate_peptide(&self, record: &FoundationTrainingRecord) -> Result<PeptidoformInput> {
        if self.inverse_decode.is_greedy() {
            self.generate_peptide_greedy(record)
        } else {
            self.generate_peptide_beam(record)
        }
    }

    /// Historical single-path greedy decoder: argmax over grammar-valid tokens,
    /// emitting EOS as soon as it is the highest-scoring valid token.
    fn generate_peptide_greedy(
        &self,
        record: &FoundationTrainingRecord,
    ) -> Result<PeptidoformInput> {
        let spectrum = FoundationSpectrum::from_training_record(record).ok_or_else(|| {
            anyhow::anyhow!("foundation inverse generation requires an observed spectrum")
        })?;
        let spectrum = self.spectrum_collator.collate(&[spectrum], &self.device)?;
        let peptide =
            self.peptide_collator
                .collate(std::slice::from_ref(record), &self.device, 0)?;
        let context = self
            .inverse
            .prepare_context(&spectrum, &peptide.context, false)?;
        let vocabulary = FoundationDiffusionVocabulary;
        let mut tokens = Vec::<u32>::new();
        let mut masses = Vec::<f32>::new();
        let mut saw_residue = false;
        let mut saw_cterm = false;

        for _ in 0..self.config.inverse.max_tokens {
            let input = compact_open_prefix(&tokens, &masses, &self.device)?;
            let output = self
                .inverse
                .forward_t_with_context(&input, &context, false)?;
            let (_, width, classes) = output.token_logits.dims3()?;
            let logits = output
                .token_logits
                .narrow(1, width - 1, 1)?
                .squeeze(1)?
                .squeeze(0)?
                .to_vec1::<f32>()?;
            if classes != FOUNDATION_OPEN_PTM_VOCAB_SIZE || logits.len() != classes {
                anyhow::bail!("foundation inverse decoder vocabulary shape mismatch");
            }
            let next = best_valid_token(&logits, saw_residue, saw_cterm).ok_or_else(|| {
                anyhow::anyhow!("foundation inverse decoder produced no valid next token")
            })?;
            if next == FOUNDATION_DIFFUSION_EOS {
                tokens.push(next);
                masses.push(0.0);
                return vocabulary
                    .decode_open_ptm(&tokens, &masses, FOUNDATION_OPEN_PTM_MASS_SCALE_DA)
                    .map_err(anyhow::Error::msg);
            }

            let mass = if matches!(
                next,
                FOUNDATION_DIFFUSION_OPEN_NTERM_MOD
                    | FOUNDATION_DIFFUSION_OPEN_RESIDUE_MOD
                    | FOUNDATION_DIFFUSION_OPEN_CTERM_MOD
            ) {
                self.inverse
                    .open_ptm_mass_prediction(&output)?
                    .ok_or_else(|| anyhow::anyhow!("open-PTM decoder is missing its mass head"))?
                    .narrow(1, width - 1, 1)?
                    .squeeze(1)?
                    .squeeze(0)?
                    .to_scalar::<f32>()?
            } else {
                0.0
            };

            if foundation_diffusion_token_residue(next).is_some() {
                saw_residue = true;
            }
            if next == FOUNDATION_DIFFUSION_OPEN_CTERM_MOD {
                saw_cterm = true;
            }
            tokens.push(next);
            masses.push(mass);
        }
        anyhow::bail!("foundation inverse generation reached max_tokens without EOS")
    }

    /// Mass-aware beam decoder for the inverse task.
    ///
    /// Keeps `beam_width` hypotheses ranked by length-normalized log-probability
    /// (countering the greedy early-EOS collapse), and, when
    /// `enforce_precursor_mass` is set and the record carries a measured
    /// precursor, forbids EOS until the running neutral mass lands within
    /// tolerance of the observed precursor and prunes beams that overshoot it.
    fn generate_peptide_beam(
        &self,
        record: &FoundationTrainingRecord,
    ) -> Result<PeptidoformInput> {
        let decode = &self.inverse_decode;
        let spectrum = FoundationSpectrum::from_training_record(record).ok_or_else(|| {
            anyhow::anyhow!("foundation inverse generation requires an observed spectrum")
        })?;
        let spectrum = self.spectrum_collator.collate(&[spectrum], &self.device)?;
        let peptide =
            self.peptide_collator
                .collate(std::slice::from_ref(record), &self.device, 0)?;
        let context = self
            .inverse
            .prepare_context(&spectrum, &peptide.context, false)?;
        let vocabulary = FoundationDiffusionVocabulary;

        let beam_width = decode.beam_width.max(1);
        let min_residues = decode.min_residues.max(1);
        let tolerance = if decode.mass_tolerance_da > 0.0 {
            decode.mass_tolerance_da
        } else {
            self.config.inverse.precursor_mass_tolerance_da
        };
        // The mass gate needs a measured precursor; without one it is silently off.
        let target_mass = match (record.context.precursor_mz, record.context.charge) {
            (Some(mz), Some(charge)) if decode.enforce_precursor_mass => {
                foundation_precursor_neutral_mass(f64::from(mz), charge).ok()
            }
            _ => None,
        };
        let enforce = decode.enforce_precursor_mass && target_mass.is_some();

        #[derive(Clone)]
        struct Beam {
            tokens: Vec<u32>,
            masses: Vec<f32>,
            log_prob: f64,
            neutral_mass: f64,
            residues: usize,
            saw_residue: bool,
            saw_cterm: bool,
        }
        let score = |log_prob: f64, residues: usize| -> f64 {
            inverse_length_normalized_score(log_prob, residues, decode.length_normalization_power)
        };

        let mut live = vec![Beam {
            tokens: Vec::new(),
            masses: Vec::new(),
            log_prob: 0.0,
            neutral_mass: FOUNDATION_PEPTIDE_WATER_MASS_DA,
            residues: 0,
            saw_residue: false,
            saw_cterm: false,
        }];
        // Finished candidates: (tokens incl. EOS, masses incl. EOS, log_prob, residues).
        let mut finished: Vec<(Vec<u32>, Vec<f32>, f64, usize)> = Vec::new();

        for _ in 0..self.config.inverse.max_tokens {
            if live.is_empty() {
                break;
            }
            let mut expansions: Vec<Beam> = Vec::new();
            for beam in &live {
                let input = compact_open_prefix(&beam.tokens, &beam.masses, &self.device)?;
                let output = self.inverse.forward_t_with_context(&input, &context, false)?;
                let (_, width, classes) = output.token_logits.dims3()?;
                let logits = output
                    .token_logits
                    .narrow(1, width - 1, 1)?
                    .squeeze(1)?
                    .squeeze(0)?
                    .to_vec1::<f32>()?;
                if classes != FOUNDATION_OPEN_PTM_VOCAB_SIZE || logits.len() != classes {
                    anyhow::bail!("foundation inverse decoder vocabulary shape mismatch");
                }
                // Numerically stable log-softmax partition.
                let max_logit = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let sum_exp: f64 = logits
                    .iter()
                    .map(|&logit| (f64::from(logit - max_logit)).exp())
                    .sum();
                let log_z = f64::from(max_logit) + sum_exp.ln();
                // One predicted open-PTM mass per step (used only for open-PTM markers).
                let predicted_open_mass = match self.inverse.open_ptm_mass_prediction(&output)? {
                    Some(mass) => Some(
                        mass.narrow(1, width - 1, 1)?
                            .squeeze(1)?
                            .squeeze(0)?
                            .to_scalar::<f32>()?,
                    ),
                    None => None,
                };

                for token in 0..classes as u32 {
                    if !token_allowed(token, beam.saw_residue, beam.saw_cterm) {
                        continue;
                    }
                    let log_prob = beam.log_prob + (f64::from(logits[token as usize]) - log_z);
                    if token == FOUNDATION_DIFFUSION_EOS {
                        if beam.residues < min_residues {
                            continue;
                        }
                        if let Some(target) = target_mass {
                            if enforce
                                && !inverse_eos_mass_consistent(
                                    beam.neutral_mass,
                                    target,
                                    tolerance,
                                )
                            {
                                continue;
                            }
                        }
                        let mut tokens = beam.tokens.clone();
                        tokens.push(FOUNDATION_DIFFUSION_EOS);
                        let mut masses = beam.masses.clone();
                        masses.push(0.0);
                        finished.push((tokens, masses, log_prob, beam.residues));
                        continue;
                    }
                    let is_open_ptm = matches!(
                        token,
                        FOUNDATION_DIFFUSION_OPEN_NTERM_MOD
                            | FOUNDATION_DIFFUSION_OPEN_RESIDUE_MOD
                            | FOUNDATION_DIFFUSION_OPEN_CTERM_MOD
                    );
                    let token_mass = if is_open_ptm {
                        f64::from(predicted_open_mass.ok_or_else(|| {
                            anyhow::anyhow!("open-PTM decoder is missing its mass head")
                        })?) * FOUNDATION_OPEN_PTM_MASS_SCALE_DA
                    } else {
                        foundation_diffusion_token_mass_da(token).ok_or_else(|| {
                            anyhow::anyhow!("inverse decoder produced a massless non-EOS token")
                        })?
                    };
                    let neutral_mass = beam.neutral_mass + token_mass;
                    let mut tokens = beam.tokens.clone();
                    tokens.push(token);
                    let mut masses = beam.masses.clone();
                    // The prefix sidecar only carries open-PTM mass; residues stay 0.0.
                    masses.push(if is_open_ptm {
                        predicted_open_mass.ok_or_else(|| {
                            anyhow::anyhow!("open-PTM decoder is missing its mass head")
                        })?
                    } else {
                        0.0
                    });
                    let is_residue = foundation_diffusion_token_residue(token).is_some();
                    expansions.push(Beam {
                        tokens,
                        masses,
                        log_prob,
                        neutral_mass,
                        residues: beam.residues + usize::from(is_residue),
                        saw_residue: beam.saw_residue || is_residue,
                        saw_cterm: beam.saw_cterm || token == FOUNDATION_DIFFUSION_OPEN_CTERM_MOD,
                    });
                }
            }
            expansions.sort_by(|left, right| {
                score(right.log_prob, right.residues).total_cmp(&score(left.log_prob, left.residues))
            });
            expansions.truncate(beam_width);
            live = expansions;
        }

        let best = finished.into_iter().max_by(|left, right| {
            score(left.2, left.3).total_cmp(&score(right.2, right.3))
        });
        match best {
            Some((tokens, masses, _, _)) => vocabulary
                .decode_open_ptm(&tokens, &masses, FOUNDATION_OPEN_PTM_MASS_SCALE_DA)
                .map_err(anyhow::Error::msg),
            None => anyhow::bail!(
                "foundation inverse beam generation produced no valid candidate (mass gate too tight or no EOS)"
            ),
        }
    }
}

#[cfg(feature = "onnx-export")]
impl FoundationModelExport for FoundationModel {
    fn export_forward(
        &self,
        context: FoundationExportContext<'_>,
    ) -> candle_onnx_export::Result<candle_onnx_export::OnnxGraph> {
        if self.config.peptide_backbone != FoundationPeptideBackbone::ResiduePairTaskTokens {
            return Err(candle_onnx_export::Error::InvalidGraph(
                "Foundation ONNX export requires the pair-task-token peptide backbone".to_string(),
            ));
        }
        if !self.config.specialists.enabled
            || !self.config.specialists.rt
            || !self.config.specialists.ms2
            || !self.config.specialists.mobility_ccs
        {
            return Err(candle_onnx_export::Error::InvalidGraph(
                "Foundation ONNX export requires RT, CCS, and MS2 specialists".to_string(),
            ));
        }
        if self.config.peptide.acquisition_invariant_ccs {
            // The graph would need the MS2-key attention mask and the acquisition-free RT/CCS
            // specialist context; refuse rather than export a model with different semantics.
            return Err(candle_onnx_export::Error::InvalidGraph(
                "Foundation ONNX export does not implement peptide.acquisition_invariant_ccs yet"
                    .to_string(),
            ));
        }
        export_foundation_forward_graph(context)
    }
}

impl PredictionModel for FoundationModel {
    fn predict_batch(&self, inputs: &[PredictionInput]) -> Result<Vec<PredictionOutput>> {
        let rt_only_without_charge = self.config.peptide.charge_invariant_rt;
        let records = inputs
            .iter()
            .map(|input| {
                let mut resolved = input.clone();
                if resolved.instrument_id.is_none() {
                    if let Some(name) = resolved.instrument_name.as_deref() {
                        resolved.instrument_id = self.instrument_id_for_name(name);
                    }
                } else if let (Some(id), Some(spec)) = (
                    resolved.instrument_id,
                    self.config.peptide.instrument_context.as_ref(),
                ) {
                    // Same contract as the exported table: a caller-named context reads its alias.
                    resolved.instrument_id = Some(spec.inference_id(id));
                }
                prediction_record_with_charge_policy(&resolved, rt_only_without_charge)
            })
            .collect::<Result<Vec<_>>>()?;
        let mut outputs = self.predict_records(&records)?;
        // Without a charge only the charge-invariant RT is defined; CCS/MS2 need a precursor.
        for (record, output) in records.iter().zip(outputs.iter_mut()) {
            if record.context.charge.is_none() {
                output.ccs = None;
                output.ms2 = None;
            }
        }
        Ok(outputs)
    }
}

pub fn read_foundation_checkpoint_metadata(
    checkpoint: impl AsRef<Path>,
) -> Result<FoundationCheckpointMetadata> {
    read_metadata(checkpoint.as_ref())
}

// Reusing normalized regression-head weights with freshly refitted TRAIN
// statistics changes their native-unit meaning. Historical v0.52 explicitly
// inherited the parent normalization; a production warm start must be equally
// strict until an explicit, tested target-space remapping exists.
fn ensure_warm_start_target_space(
    checkpoint: FoundationTargetNormalizationConfig,
    active: FoundationTargetNormalizationConfig,
) -> Result<()> {
    if checkpoint != active {
        anyhow::bail!(
            "foundation warm-start target normalization does not match current TRAIN targets; \
             refusing to load regression weights in a different target space"
        );
    }
    Ok(())
}

fn read_metadata(checkpoint: &Path) -> Result<FoundationCheckpointMetadata> {
    let path = checkpoint.join("metadata.yaml");
    let metadata: FoundationCheckpointMetadata = serde_yaml::from_str(
        &fs::read_to_string(&path)
            .with_context(|| format!("read foundation metadata {}", path.display()))?,
    )
    .with_context(|| format!("parse foundation metadata {}", path.display()))?;
    metadata.validate()?;
    Ok(metadata)
}

fn outputs_to_predictions(
    output: &FoundationMultiTaskOutput,
    normalization: FoundationTargetNormalizationConfig,
    expected: usize,
) -> Result<Vec<PredictionOutput>> {
    let rt = normalization
        .rt
        .denormalize_tensor(&output.rt)?
        .squeeze(1)?
        .to_vec1::<f32>()?;
    let ccs = normalization
        .ccs
        .denormalize_tensor(&output.ccs)?
        .squeeze(1)?
        .to_vec1::<f32>()?;
    let ms2 = output.ms2.to_vec3::<f32>()?;
    if rt.len() != expected || ccs.len() != expected || ms2.len() != expected {
        anyhow::bail!("foundation prediction batch length mismatch");
    }
    Ok((0..expected)
        .map(|index| PredictionOutput {
            rt: Some(rt[index]),
            ccs: Some(ccs[index]),
            ms2: Some(ms2[index].clone()),
        })
        .collect())
}

fn compact_open_prefix(
    tokens: &[u32],
    masses: &[f32],
    device: &Device,
) -> Result<FoundationCausalInputBatch> {
    if tokens.len() != masses.len() {
        anyhow::bail!("foundation inverse prefix token/mass lengths differ");
    }
    let width = tokens.len() + 1;
    let mut shifted = vec![FOUNDATION_DIFFUSION_PAD; width];
    let mut modification_features = vec![0.0f32; width * 2];
    for (position, (&token, &mass)) in tokens.iter().zip(masses).enumerate() {
        shifted[position + 1] = token;
        modification_features[(position + 1) * 2] = mass;
        modification_features[(position + 1) * 2 + 1] = if matches!(
            token,
            FOUNDATION_DIFFUSION_OPEN_NTERM_MOD
                | FOUNDATION_DIFFUSION_OPEN_RESIDUE_MOD
                | FOUNDATION_DIFFUSION_OPEN_CTERM_MOD
        ) {
            1.0
        } else {
            0.0
        };
    }
    Ok(FoundationCausalInputBatch {
        input_tokens: Tensor::from_vec(shifted, (1, width), device)?.to_dtype(DType::U32)?,
        token_mask: Tensor::ones((1, width), DType::F32, device)?,
        modification_features: Tensor::from_vec(modification_features, (1, width, 2), device)?,
    })
}

fn best_valid_token(logits: &[f32], saw_residue: bool, saw_cterm: bool) -> Option<u32> {
    logits
        .iter()
        .enumerate()
        .filter(|(token, value)| {
            value.is_finite() && token_allowed(*token as u32, saw_residue, saw_cterm)
        })
        .max_by(|left, right| left.1.total_cmp(right.1))
        .map(|(token, _)| token as u32)
}

fn token_allowed(token: u32, saw_residue: bool, saw_cterm: bool) -> bool {
    if token == FOUNDATION_DIFFUSION_PAD || token == FOUNDATION_DIFFUSION_MASK {
        return false;
    }
    if token == FOUNDATION_DIFFUSION_EOS {
        return saw_residue;
    }
    if token == FOUNDATION_DIFFUSION_OPEN_NTERM_MOD {
        return !saw_residue && !saw_cterm;
    }
    if token == FOUNDATION_DIFFUSION_OPEN_CTERM_MOD {
        return saw_residue;
    }
    if token == FOUNDATION_DIFFUSION_OPEN_RESIDUE_MOD {
        return saw_residue && !saw_cterm;
    }
    foundation_diffusion_token_residue(token).is_some() && !saw_cterm
}

/// Length-normalized beam score: total log-probability divided by `residues^power`.
/// `power == 1.0` fully normalizes (counters the short-sequence bias that causes
/// the greedy early-EOS collapse); `power == 0.0` reduces to raw log-probability.
fn inverse_length_normalized_score(log_prob: f64, residues: usize, power: f64) -> f64 {
    log_prob / (residues.max(1) as f64).powf(power)
}

/// Whether a completed candidate's running neutral mass matches the observed
/// precursor within tolerance, so EOS may be emitted.
fn inverse_eos_mass_consistent(neutral_mass: f64, target: f64, tolerance: f64) -> bool {
    (neutral_mass - target).abs() <= tolerance
}

/// Whether a partial candidate's neutral mass has already exceeded the precursor
/// beyond tolerance, so the beam can never complete and must be pruned.
fn inverse_mass_overshoots(neutral_mass: f64, target: f64, tolerance: f64) -> bool {
    neutral_mass > target + tolerance
}

fn no_corruption() -> FoundationCorruptionConfig {
    FoundationCorruptionConfig {
        residue_mask_probability: 0.0,
        chemistry_mask_probability: 0.0,
        ..FoundationCorruptionConfig::default()
    }
}

/// Monoisotopic [M+zH]z+ m/z of a peptidoform: what prediction fills in when a caller gives a
/// charge but no measured precursor m/z.
pub fn theoretical_precursor_mz(peptide: &PeptidoformInput, charge: i32) -> Result<f32> {
    anyhow::ensure!(
        charge > 0,
        "precursor charge must be positive, got {charge}"
    );
    let neutral_mass = foundation_peptidoform_neutral_mass(peptide).map_err(anyhow::Error::msg)?;
    Ok(((neutral_mass + f64::from(charge) * PROTON_MASS_DA) / f64::from(charge)) as f32)
}

/// The record as a caller that knows only the peptide and charge sends it: no instrument, no
/// NCE, and the theoretical precursor m/z (as [`FoundationModel`] prediction fills it) in place
/// of the measured one. Without a usable charge or peptide mass the m/z is dropped.
pub fn blind_prediction_record(mut record: FoundationTrainingRecord) -> FoundationTrainingRecord {
    record.context.instrument_id = Some(0);
    record.context.instrument_name = None;
    record.context.nce = None;
    record.context.precursor_mz = record
        .context
        .charge
        .and_then(|charge| theoretical_precursor_mz(&record.peptidoform, charge).ok());
    record
}

pub(crate) fn prediction_record(input: &PredictionInput) -> Result<FoundationTrainingRecord> {
    prediction_record_with_charge_policy(input, false)
}

/// Build a prediction record, optionally accepting a missing charge.
///
/// `allow_absent_charge` is only valid for `charge_invariant_rt` models: the record then
/// carries no charge (and no derived m/z), so only its RT output is meaningful.
pub(crate) fn prediction_record_with_charge_policy(
    input: &PredictionInput,
    allow_absent_charge: bool,
) -> Result<FoundationTrainingRecord> {
    if input.sequence.is_empty() {
        anyhow::bail!("foundation prediction sequence cannot be empty");
    }
    let charge = match input.charge {
        Some(charge) if charge > 0 => Some(charge),
        None if allow_absent_charge => None,
        _ => anyhow::bail!("foundation RT/CCS/MS2 prediction requires positive charge"),
    };
    let peptide_len = input.sequence.chars().count();
    let modifications = input
        .modifications
        .iter()
        .map(|modification| {
            let (site, residue_index) = match modification.site {
                PredictionModificationSite::Residue(index) => {
                    if index >= peptide_len {
                        anyhow::bail!(
                            "foundation prediction modification residue index {index} is outside peptide length {peptide_len}"
                        );
                    }
                    (FoundationModificationSite::Residue(index), index)
                }
                PredictionModificationSite::NTerm => (FoundationModificationSite::NTerm, 0),
                PredictionModificationSite::CTerm => (
                    FoundationModificationSite::CTerm,
                    peptide_len.saturating_sub(1),
                ),
            };
            Ok(match modification.unimod_id {
                Some(unimod_id) => FoundationModification::unimod(
                    site,
                    residue_index,
                    unimod_id,
                    modification.mass_delta,
                ),
                None => FoundationModification::mass_delta_at_site(
                    site,
                    residue_index,
                    modification.mass_delta,
                ),
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let peptidoform = PeptidoformInput {
        sequence: input.sequence.clone(),
        modifications,
    };

    let precursor_mz = match (input.precursor_mz, charge) {
        (Some(mz), _) if mz.is_finite() && mz > 0.0 => Some(mz),
        (Some(mz), _) => anyhow::bail!(
            "foundation prediction precursor m/z must be positive and finite, got {mz}"
        ),
        (None, Some(charge)) => Some(theoretical_precursor_mz(&peptidoform, charge)?),
        (None, None) => None,
    };

    Ok(FoundationTrainingRecord {
        peptidoform,
        retention_time: RetentionTimeLabels::default(),
        ccs: None,
        fragments: Vec::new(),
        observed_spectrum_peaks: Vec::new(),
        context: TrainingContext {
            charge,
            precursor_mz,
            nce: input.nce.filter(|value| value.is_finite()),
            instrument_id: input.instrument_id,
            instrument_name: input.instrument_name.clone(),
            ion_mobility: None,
            gradient_seconds: None,
        },
        run_id: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::{BTreeMap, HashMap};

    #[test]
    fn absent_charge_is_rejected_unless_rt_is_charge_invariant() {
        let input = PredictionInput::unmodified("PEPTIDE");
        assert!(prediction_record(&input).is_err());
        let record = prediction_record_with_charge_policy(&input, true).unwrap();
        assert_eq!(record.context.charge, None);
        assert_eq!(record.context.precursor_mz, None);
        let mut bad = input.clone();
        bad.charge = Some(0);
        assert!(prediction_record_with_charge_policy(&bad, true).is_err());
    }

    /// Small production-shaped pair model (all specialists on) with reproducible weights.
    pub(crate) fn deterministic_pair_model(charge_invariant_rt: bool) -> FoundationModel {
        let mut config = FoundationModelConfig::default();
        config.peptide_backbone = FoundationPeptideBackbone::ResiduePairTaskTokens;
        config.peptide.max_sequence_len = 16;
        config.peptide.graph_hidden_dim = 32;
        config.peptide.graph_layers = 1;
        config.peptide.model_dim = 64;
        config.peptide.num_attention_heads = 4;
        config.peptide.transformer_ff_dim = 128;
        config.peptide.transformer_layers = 2;
        config.peptide.dropout = 0.0;
        config.peptide.charge_invariant_rt = charge_invariant_rt;
        config.specialists.ms2_context_layers = 1;
        config.specialists.ms2_fragment_layers = 1;
        config.specialists.mobility_layers = 1;
        config.specialists.mlp_hidden_dim = 64;
        config.specialists.mlp_bottleneck_dim = 32;
        config.inverse.max_tokens = 20;
        config.inverse.model_dim = 16;
        config.inverse.num_attention_heads = 2;
        config.inverse.feed_forward_dim = 32;
        config.inverse.spectrum_layers = 1;
        config.inverse.decoder_layers = 1;
        config.inverse.dropout = 0.0;
        let model = FoundationModel::new(
            config,
            FoundationTargetNormalizationConfig::default(),
            vec!["unknown".into()],
            Device::Cpu,
        )
        .unwrap();
        let data = model.varmap().data().lock().unwrap();
        let mut names = data.keys().cloned().collect::<Vec<_>>();
        names.sort();
        for name in names {
            let var = &data[&name];
            let mut state = name.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
                (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
            });
            let values = (0..var.elem_count())
                .map(|_| {
                    state = state
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1_442_695_040_888_963_407);
                    ((state >> 33) % 2001) as f32 / 1000.0 * 0.08 - 0.08
                })
                .collect::<Vec<_>>();
            var.set(&Tensor::from_vec(values, var.shape(), var.device()).unwrap())
                .unwrap();
        }
        drop(data);
        model
    }

    #[test]
    fn slim_pair_width_builds_predicts_and_round_trips() {
        let base = deterministic_pair_model(false);
        let mut config = base.config().clone();
        // Unset widths stay out of serialized metadata (legacy checkpoints byte-identical).
        let yaml = serde_yaml::to_string(&config.peptide).unwrap();
        assert!(!yaml.contains("pair_dim") && !yaml.contains("pair_ff_dim"));
        config.peptide.pair_dim = Some(16);
        config.peptide.pair_ff_dim = Some(24);
        assert!(!config
            .peptide
            .parameter_compatible_with(&base.config().peptide));
        let mut explicit = base.config().peptide.clone();
        explicit.pair_dim = Some(128);
        assert!(explicit.parameter_compatible_with(&base.config().peptide));
        // Strict warm start (load_weights) treats explicit historical widths like unset ones.
        let mut explicit_model = base.config().clone();
        explicit_model.peptide.pair_dim = Some(128);
        explicit_model.peptide.pair_ff_dim = Some(512);
        assert!(explicit_model.warm_start_compatible_with(base.config()));
        assert!(base.config().warm_start_compatible_with(&explicit_model));
        assert!(!config.warm_start_compatible_with(base.config()));
        let model = FoundationModel::new(
            config.clone(),
            FoundationTargetNormalizationConfig::default(),
            vec!["unknown".into()],
            Device::Cpu,
        )
        .unwrap();
        {
            let data = model.varmap().data().lock().unwrap();
            let dims = |name: &str| data[name].shape().dims().to_vec();
            assert_eq!(dims("peptide.encoder.pair.init_left.weight"), vec![16, 64]);
            assert_eq!(
                dims("peptide.encoder.interaction.0.pair_transition_in.weight"),
                vec![24, 16]
            );
        }
        // Slim widths warm-start every non-pair tensor from the full-width model.
        let root = std::env::temp_dir().join(format!("redeem_slim_pair_{}", std::process::id()));
        let metadata = |model: &FoundationModel| FoundationCheckpointMetadata {
            schema: "redeem.foundation.model".into(),
            model: model.config().clone(),
            target_normalization: FoundationTargetNormalizationConfig::default(),
            completed_epochs: 0,
            best_validation_loss: None,
            corpus_fingerprint: None,
            benchmark_fingerprint: None,
            instrument_names: vec!["unknown".into()],
        };
        base.save_checkpoint(root.join("wide"), &metadata(&base))
            .unwrap();
        let mut slim = model;
        let report = slim.load_compatible_weights(root.join("wide")).unwrap();
        assert!(report.loaded_variables > 0 && report.shape_mismatches > 0);
        let inputs = charge_variant_inputs();
        let before = slim.predict_batch(&inputs[1..]).unwrap();
        slim.save_checkpoint(root.join("slim"), &metadata(&slim))
            .unwrap();
        let saved = std::fs::read_to_string(root.join("slim/metadata.yaml")).unwrap();
        assert!(saved.contains("pair_dim: 16") && saved.contains("pair_ff_dim: 24"));
        let loaded = FoundationModel::load(root.join("slim"), Device::Cpu).unwrap();
        let after = loaded.predict_batch(&inputs[1..]).unwrap();
        for (a, b) in before.iter().zip(&after) {
            assert!(a.rt.unwrap().is_finite());
            assert_eq!(a.rt, b.rt);
            assert_eq!(a.ccs, b.ccs);
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    /// Writes a slim-pair checkpoint warm-started from `SLIM_PAIR_FROM` (pair tensors random) to
    /// `SLIM_PAIR_OUT` with widths `SLIM_PAIR_DIM` / `SLIM_PAIR_FF_DIM`, for ONNX export parity
    /// checks of the slim architecture before training one.
    #[test]
    #[ignore]
    fn write_slim_pair_checkpoint() {
        let (Some(from), Some(out)) = (
            std::env::var_os("SLIM_PAIR_FROM"),
            std::env::var_os("SLIM_PAIR_OUT"),
        ) else {
            eprintln!("skipped: set SLIM_PAIR_FROM and SLIM_PAIR_OUT");
            return;
        };
        let width = |k: &str, d: usize| std::env::var(k).map_or(d, |v| v.parse().unwrap());
        let mut metadata = read_metadata(Path::new(&from)).unwrap();
        metadata.model.peptide.pair_dim = Some(width("SLIM_PAIR_DIM", 64));
        metadata.model.peptide.pair_ff_dim = Some(width("SLIM_PAIR_FF_DIM", 128));
        // Optional further slimming of the atom graph and every residue feed-forward.
        if let Ok(v) = std::env::var("SLIM_GRAPH_HIDDEN_DIM") {
            metadata.model.peptide.graph_hidden_dim = v.parse().unwrap();
        }
        if let Ok(v) = std::env::var("SLIM_TRANSFORMER_FF_DIM") {
            metadata.model.peptide.transformer_ff_dim = v.parse().unwrap();
        }
        let mut model = FoundationModel::new(
            metadata.model.clone(),
            metadata.target_normalization.clone(),
            metadata.instrument_names.clone(),
            Device::Cpu,
        )
        .unwrap();
        let report = model.load_compatible_weights(&from).unwrap();
        eprintln!("slim warm start {report:?}");
        model.save_checkpoint(&out, &metadata).unwrap();
        for extra in ["context_fallback.tsv"] {
            let src = Path::new(&from).join(extra);
            if src.exists() {
                std::fs::copy(src, Path::new(&out).join(extra)).unwrap();
            }
        }
    }

    /// One peptide under several precursor contexts, including an absent charge.
    fn charge_variant_inputs() -> Vec<PredictionInput> {
        let mut inputs = Vec::new();
        for (charge, nce, instrument) in [
            (None, None, None),
            (Some(2), Some(28.0), Some(3)),
            (Some(3), Some(35.0), Some(5)),
            (Some(4), None, Some(1)),
        ] {
            let mut input = PredictionInput::unmodified("PEPTMIDEK");
            input.charge = charge;
            input.nce = nce;
            input.instrument_id = instrument;
            inputs.push(input);
        }
        inputs
    }

    #[test]
    fn record_embeddings_expose_instrument_dependence() {
        let records = |model: &FoundationModel, instrument: u32| {
            let mut input = PredictionInput::unmodified("PEPTMIDEK");
            input.charge = Some(2);
            input.nce = Some(28.0);
            input.instrument_id = Some(instrument);
            let record = prediction_record(&input).unwrap();
            model.record_embeddings(&[record.clone(), record]).unwrap()
        };
        for charge_invariant_rt in [false, true] {
            let model = deterministic_pair_model(charge_invariant_rt);
            let a = records(&model, 1);
            let b = records(&model, 5);
            let dim = model.config().peptide.model_dim;
            assert_eq!(a.peptide.len(), 2);
            assert_eq!(a.peptide[0].len(), dim);
            let [rt_a, _, ms2_a] = a.task_tokens.as_ref().unwrap();
            let [rt_b, _, ms2_b] = b.task_tokens.as_ref().unwrap();
            assert_eq!(ms2_a[0].len(), dim);
            // The instrument enters through the MS2 task token.
            assert_ne!(ms2_a[0], ms2_b[0]);
            // Context isolation keeps the shared trunk instrument-free; without it the
            // instrument reaches the global and RT tokens through attention.
            assert_eq!(a.peptide[0] == b.peptide[0], charge_invariant_rt);
            assert_eq!(rt_a[0] == rt_b[0], charge_invariant_rt);
        }
        let model = deterministic_pair_model(false);
        let tables = model.instrument_embedding_tables().unwrap();
        assert!(!tables.is_empty());
        for (name, rows) in &tables {
            assert!(name.contains("instrument"));
            assert_eq!(rows.len(), model.config().peptide.instrument_vocab_size);
        }
    }

    #[test]
    fn predict_batch_returns_rt_only_rows_without_charge() {
        let legacy = deterministic_pair_model(false);
        let error = legacy.predict_batch(&charge_variant_inputs()).unwrap_err();
        assert!(error.to_string().contains("requires positive charge"));

        let model = deterministic_pair_model(true);
        let outputs = model.predict_batch(&charge_variant_inputs()).unwrap();
        assert_eq!(outputs.len(), 4);
        assert!(outputs[0].ccs.is_none() && outputs[0].ms2.is_none());
        let rt = outputs[0].rt.unwrap();
        for output in &outputs[1..] {
            assert!(output.ccs.is_some() && output.ms2.is_some());
            assert_eq!(output.rt.unwrap().to_bits(), rt.to_bits());
        }
        assert_ne!(outputs[1].ccs, outputs[2].ccs);
        // Rows are independent: a charge-less row predicted alone gives the same RT.
        let alone = model.predict_batch(&charge_variant_inputs()[..1]).unwrap();
        assert_eq!(alone[0].rt.unwrap().to_bits(), rt.to_bits());
    }

    #[test]
    fn legacy_checkpoint_warm_starts_charge_invariant_model() {
        let root = std::env::temp_dir().join(format!(
            "redeem-charge-invariant-warm-start-{}",
            std::process::id()
        ));
        let legacy = deterministic_pair_model(false);
        let metadata = FoundationCheckpointMetadata::new(
            legacy.config().clone(),
            legacy.normalization,
            legacy.instrument_names.clone(),
        );
        legacy.save_checkpoint(&root, &metadata).unwrap();
        let saved = std::fs::read_to_string(root.join("metadata.yaml")).unwrap();
        assert!(!saved.contains("charge_invariant_rt"));

        let mut config = legacy.config().clone();
        config.peptide.charge_invariant_rt = true;
        let mut invariant = FoundationModel::new(
            config.clone(),
            legacy.normalization,
            legacy.instrument_names.clone(),
            Device::Cpu,
        )
        .unwrap();
        invariant.load_weights(&root).unwrap();
        let weights = |model: &FoundationModel| {
            let data = model.varmap().data().lock().unwrap();
            let mut names = data.keys().cloned().collect::<Vec<_>>();
            names.sort();
            names
                .iter()
                .map(|name| {
                    data[name]
                        .as_tensor()
                        .flatten_all()
                        .unwrap()
                        .to_vec1::<f32>()
                        .unwrap()
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(weights(&invariant), weights(&legacy));

        // Any real architecture difference is still rejected.
        config.peptide.transformer_layers += 1;
        let mut different = FoundationModel::new(
            config,
            legacy.normalization,
            legacy.instrument_names.clone(),
            Device::Cpu,
        )
        .unwrap();
        let error = different.load_weights(&root).unwrap_err();
        std::fs::remove_dir_all(&root).unwrap();
        assert!(error.to_string().contains("architecture does not match"));
    }

    #[test]
    fn charge_invariant_rt_requires_pair_backbone() {
        let mut config = FoundationModelConfig::default();
        config.peptide.charge_invariant_rt = true;
        config.peptide_backbone = FoundationPeptideBackbone::ResidueTransformer;
        assert!(config
            .validate()
            .unwrap_err()
            .to_string()
            .contains("residue_pair_task_tokens"));
        config.peptide_backbone = FoundationPeptideBackbone::ResiduePairTaskTokens;
        config.validate().unwrap();
    }

    #[cfg(feature = "onnx-export")]
    #[test]
    fn charge_invariant_export_isolates_rt_from_context_inputs() {
        let mut legacy = deterministic_pair_model(false);
        legacy.normalization = standardized_export_normalization();
        assert!(
            !legacy
                .export_manifest()
                .unwrap()
                .rt_precursor_context_invariant
        );
        let legacy = legacy.export_forward_onnx_from_weights().unwrap();
        assert!(!legacy.has_initializer("context_isolation_bias"));
        assert!(!legacy
            .nodes()
            .iter()
            .any(|node| node.op_type == "ConstantOfShape"));

        let mut model = deterministic_pair_model(true);
        model.normalization = standardized_export_normalization();
        assert!(
            model
                .export_manifest()
                .unwrap()
                .rt_precursor_context_invariant
        );
        let graph = model.export_forward_onnx_from_weights().unwrap();
        assert_eq!(graph.outputs().len(), 3);
        assert!(graph.has_initializer("context_isolation_bias"));
        let interaction_bias_uses = graph
            .nodes()
            .iter()
            .filter(|node| {
                node.inputs
                    .iter()
                    .any(|input| input == "context_isolation_bias")
            })
            .count();
        // The composed export embeds the encoder once per output path (RT backbone, CCS, MS2);
        // every interaction attention in every copy must apply the isolation bias.
        let attention_logits = graph
            .nodes()
            .iter()
            .filter(|node| node.name.contains(".masked_attention_logits"))
            .count();
        assert!(interaction_bias_uses > 0);
        assert_eq!(
            interaction_bias_uses, attention_logits,
            "every interaction block must apply the isolation bias"
        );
        assert_eq!(
            interaction_bias_uses % model.config.peptide.transformer_layers,
            0
        );
        // The token axis is dynamic, so each block crops the max-length bias to the runtime
        // token count before adding it (a fixed [T,T] bias cannot broadcast to short batches).
        let cropped_bias_uses = graph
            .nodes()
            .iter()
            .filter(|node| node.name.contains(".masked_attention_logits"))
            .filter(|node| {
                node.inputs
                    .iter()
                    .any(|input| input.ends_with("context_isolation_bias_runtime"))
            })
            .count();
        assert_eq!(cropped_bias_uses, attention_logits);
        assert!(graph
            .nodes()
            .iter()
            .any(|node| node.op_type == "ConstantOfShape"));
    }

    /// Write a charge-invariant ONNX artifact plus native inputs/outputs for an external
    /// ONNX Runtime check (`scripts/verify_foundation_charge_invariant_onnx.py`).
    #[cfg(feature = "onnx-export")]
    #[test]
    #[ignore = "set REDEEM_CHARGE_INVARIANT_ORT_DIR, then run the ORT verification script"]
    fn dump_charge_invariant_onnx_for_ort() {
        let root = std::path::PathBuf::from(
            std::env::var("REDEEM_CHARGE_INVARIANT_ORT_DIR").expect("output directory"),
        );
        for (label, invariant) in [("invariant", true), ("legacy", false)] {
            let dir = root.join(label);
            std::fs::create_dir_all(&dir).unwrap();
            let mut model = deterministic_pair_model(invariant);
            model.normalization = standardized_export_normalization();
            model
                .save_forward_onnx_from_weights(dir.join("model.onnx"))
                .unwrap();
            let mut index = String::new();
            let mut write = |case: usize, name: &str, tensor: &Tensor| {
                let (dtype, bytes) = match tensor.dtype() {
                    DType::U32 => (
                        "uint32",
                        tensor
                            .flatten_all()
                            .unwrap()
                            .to_vec1::<u32>()
                            .unwrap()
                            .iter()
                            .flat_map(|v| v.to_le_bytes())
                            .collect::<Vec<_>>(),
                    ),
                    _ => (
                        "float32",
                        tensor
                            .to_dtype(DType::F32)
                            .unwrap()
                            .flatten_all()
                            .unwrap()
                            .to_vec1::<f32>()
                            .unwrap()
                            .iter()
                            .flat_map(|v| v.to_le_bytes())
                            .collect::<Vec<_>>(),
                    ),
                };
                let file = format!("case{case}.{name}.bin");
                std::fs::write(dir.join(&file), bytes).unwrap();
                let dims = tensor
                    .dims()
                    .iter()
                    .map(usize::to_string)
                    .collect::<Vec<_>>()
                    .join(",");
                index.push_str(&format!("{case}\t{name}\t{dtype}\t{dims}\t{file}\n"));
            };
            for (case, input) in charge_variant_inputs().iter().enumerate() {
                // The legacy model needs a charge; give its absent-charge case charge 1.
                let mut input = input.clone();
                if !invariant && input.charge.is_none() {
                    input.charge = Some(1);
                }
                let record = prediction_record_with_charge_policy(&input, invariant).unwrap();
                let batch = model
                    .peptide_collator
                    .collate(&[record], &model.device, 0)
                    .unwrap();
                let (i, c) = (&batch.input, &batch.context);
                for (name, tensor) in [
                    ("atom_features", &i.atom_features),
                    ("adjacency", &i.adjacency),
                    ("atom_mask", &i.atom_mask),
                    ("residue_ids", &i.residue_ids),
                    ("residue_mask", &i.residue_mask),
                    ("charge", &c.charge),
                    ("charge_present", &c.charge_present),
                    ("precursor_mz", &c.precursor_mz),
                    ("precursor_mz_present", &c.precursor_mz_present),
                    ("nce", &c.nce),
                    ("nce_present", &c.nce_present),
                    ("instrument_ids", &c.instrument_ids),
                    ("instrument_present", &c.instrument_present),
                ] {
                    write(case, name, tensor);
                }
                let output = model.forward_properties_t(i, c, false).unwrap();
                write(case, "native_rt", &output.rt);
                write(case, "native_ccs", &output.ccs);
                write(case, "native_ms2", &output.ms2);
            }
            std::fs::write(dir.join("index.tsv"), index).unwrap();
        }
    }

    #[test]
    fn production_input_maps_terminal_and_residue_modifications() {
        let mut input = PredictionInput::unmodified("PEPTIDE");
        input.charge = Some(2);
        input.modifications = vec![
            crate::models::model_interface::PredictionModification {
                site: PredictionModificationSite::Residue(2),
                mass_delta: 15.994_915,
                unimod_id: Some(35),
            },
            crate::models::model_interface::PredictionModification {
                site: PredictionModificationSite::NTerm,
                mass_delta: 42.010_567,
                unimod_id: Some(1),
            },
        ];
        let record = prediction_record(&input).unwrap();
        assert_eq!(record.peptidoform.modifications.len(), 2);
        assert!(record.context.precursor_mz.unwrap() > 0.0);
    }

    #[test]
    fn warm_start_requires_identical_rt_and_ccs_target_space() {
        use super::super::normalization::FoundationRegressionNormalizationStrategy;

        let mut saved = FoundationTargetNormalizationConfig::default();
        saved.rt.strategy = FoundationRegressionNormalizationStrategy::TrainStandardize;
        saved.rt.mean = Some(20.0);
        saved.rt.standard_deviation = Some(4.0);
        saved.rt.label_count = 128;
        saved.ccs.strategy = FoundationRegressionNormalizationStrategy::TrainStandardize;
        saved.ccs.mean = Some(450.0);
        saved.ccs.standard_deviation = Some(60.0);
        saved.ccs.label_count = 100;

        assert!(ensure_warm_start_target_space(saved, saved).is_ok());

        let mut changed_rt = saved;
        changed_rt.rt.mean = Some(21.0);
        let rt_error = ensure_warm_start_target_space(saved, changed_rt)
            .expect_err("different TRAIN RT statistics must fail closed");
        assert!(rt_error.to_string().contains("target normalization"));

        let mut changed_ccs = saved;
        changed_ccs.ccs.standard_deviation = Some(61.0);
        assert!(ensure_warm_start_target_space(saved, changed_ccs).is_err());

        let mut changed_policy = saved;
        changed_policy.rt.strategy = FoundationRegressionNormalizationStrategy::None;
        assert!(ensure_warm_start_target_space(saved, changed_policy).is_err());
    }

    #[test]
    fn specialist_size_fields_default_to_historical_values() {
        let legacy = "enabled: true\nrt: true\nms2: true\nmobility_ccs: true\nms2_residual_blend: true\nms2_fragment_tokens: false\nmobility_length_mass: false\n";
        let parsed: FoundationSpecialistConfig = serde_yaml::from_str(legacy).unwrap();
        assert_eq!(parsed, FoundationSpecialistConfig::default());
        assert_eq!(
            (
                parsed.ms2_context_layers,
                parsed.ms2_fragment_layers,
                parsed.mobility_layers,
                parsed.mlp_hidden_dim,
                parsed.mlp_bottleneck_dim
            ),
            (3, 2, 2, 640, 320)
        );
    }

    #[cfg(feature = "onnx-export")]
    fn standardized_export_normalization() -> FoundationTargetNormalizationConfig {
        let mut normalization = FoundationTargetNormalizationConfig::default();
        for (target, mean, sd) in [
            (&mut normalization.rt, 50.0, 20.0),
            (&mut normalization.ccs, 450.0, 100.0),
        ] {
            target.strategy =
                super::super::normalization::FoundationRegressionNormalizationStrategy::TrainStandardize;
            target.mean = Some(mean);
            target.standard_deviation = Some(sd);
            target.label_count = 1;
        }
        normalization
    }

    #[cfg(feature = "onnx-export")]
    #[test]
    fn model_owned_export_manifest_matches_model_configuration() {
        let config = compact_v4_config();
        let unresolved = FoundationModel::new(
            config.clone(),
            FoundationTargetNormalizationConfig::default(),
            vec!["unknown".into()],
            Device::Cpu,
        )
        .unwrap();
        assert!(unresolved.export_manifest().is_err());
        assert!(unresolved.export_forward_onnx_from_weights().is_err());
        let model = FoundationModel::new(
            config.clone(),
            standardized_export_normalization(),
            vec!["unknown".into()],
            Device::Cpu,
        )
        .unwrap();
        let manifest = model.export_manifest().unwrap();
        let recorded = manifest.target_normalization.unwrap();
        assert_eq!(recorded.rt.mean, 50.0);
        assert_eq!(recorded.ccs.standard_deviation, 100.0);
        assert_eq!(manifest.regression_output_space, "train-standardized");

        assert_eq!(manifest.sequence_length, config.peptide.max_sequence_len);
        assert_eq!(
            manifest.instrument_vocabulary_size,
            config.peptide.instrument_vocab_size
        );
        assert_eq!(manifest.output_names, ["rt", "ccs", "ms2"]);
    }

    #[cfg(feature = "onnx-export")]
    #[test]
    fn model_owned_export_rejects_uncomposed_forward_graph_without_placeholders() {
        let config = compact_v4_config();
        let model = FoundationModel::new(
            config.clone(),
            FoundationTargetNormalizationConfig::default(),
            vec!["unknown".into()],
            Device::Cpu,
        )
        .unwrap();
        let error = model
            .export_forward_onnx(&FoundationExportInitializers::with_zero_heads(&config))
            .unwrap_err();

        assert!(error
            .to_string()
            .contains("Foundation forward composition is blocked"));
    }

    #[cfg(feature = "onnx-export")]
    #[test]
    fn model_owned_weight_export_builds_rt_ccs_ms2_graph() {
        let config = compact_v4_config();
        let model = FoundationModel::new(
            config,
            standardized_export_normalization(),
            vec!["unknown".into()],
            Device::Cpu,
        )
        .unwrap();
        let graph = model
            .export_forward_onnx_from_weights()
            .expect("model-owned checkpoint tensors should build the full graph");

        assert_eq!(
            graph
                .inputs()
                .iter()
                .map(|input| input.name.as_str())
                .collect::<Vec<_>>(),
            model
                .export_manifest()
                .unwrap()
                .input_names
                .iter()
                .map(String::as_str)
                .collect::<Vec<_>>()
        );
        assert_eq!(
            graph
                .outputs()
                .iter()
                .map(|output| output.name.as_str())
                .collect::<Vec<_>>(),
            ["rt", "ccs", "ms2"]
        );
        assert!(graph.nodes().iter().any(|node| node.op_type == "Gemm"));
        assert!(graph
            .nodes()
            .iter()
            .any(|node| node.op_type == "LayerNormalization"));
        assert!(graph.has_initializer("chemistry.atom_input.weight"));
        assert!(graph.has_initializer("specialists.rt.output.weight"));
        assert!(graph.has_initializer("specialists.mobility_ccs.output.weight"));
        assert!(graph.has_initializer("specialists.ms2.presence.weight"));

        let model_proto = graph.to_model_proto(&ExportOptions::default());
        let graph_proto = model_proto
            .graph
            .expect("serialized ONNX model should contain a graph");
        assert_eq!(graph_proto.input.len(), 13);
        assert_eq!(graph_proto.output.len(), 3);
        assert!(!graph_proto.node.is_empty());
        assert!(!graph_proto.initializer.is_empty());

        let artifact_path = std::env::temp_dir().join(format!(
            "redeem-foundation-forward-{}.onnx",
            std::process::id()
        ));
        model
            .save_forward_onnx_from_weights(&artifact_path)
            .expect("model-owned graph should save as an ONNX artifact");
        let artifact_size = std::fs::metadata(&artifact_path)
            .expect("saved ONNX artifact should exist")
            .len();
        assert!(artifact_size > 0);
        std::fs::remove_file(artifact_path).expect("test artifact cleanup should succeed");
    }

    #[cfg(feature = "onnx-export")]
    #[test]
    fn encoder_graph_hook_is_model_owned_and_fails_closed_without_mutation() {
        let config = compact_v4_config();
        let model = FoundationModel::new(
            config.clone(),
            FoundationTargetNormalizationConfig::default(),
            vec!["unknown".into()],
            Device::Cpu,
        )
        .unwrap();
        let metadata = FoundationCheckpointMetadata::new(
            config.clone(),
            FoundationTargetNormalizationConfig::default(),
            vec!["unknown".into()],
        );
        let initializers = FoundationExportInitializers::default();
        let context = FoundationExportContext::new(&metadata, &initializers);
        let mut graph = context.build_atom_input_graph();
        let expected_inputs = FoundationExportManifest::for_model(model.config()).input_names;
        assert_eq!(
            graph
                .inputs()
                .iter()
                .map(|input| input.name.as_str())
                .collect::<Vec<_>>(),
            expected_inputs
                .iter()
                .map(String::as_str)
                .collect::<Vec<_>>()
        );
        assert_eq!(graph.inputs().len(), 13);
        let input_count = graph.inputs().len();
        let node_count = graph.nodes().len();

        let tensors = FoundationTensorTable::from_tensors(HashMap::new());
        let error = model
            .emit_encoder_onnx(&mut graph, &context, &tensors)
            .unwrap_err();

        assert!(error
            .to_string()
            .contains("missing Foundation encoder checkpoint namespace"));
        assert_eq!(graph.inputs().len(), input_count);
        assert_eq!(graph.nodes().len(), node_count);
        assert!(graph.initializers().is_empty());
    }

    fn parameter_breakdown(config: FoundationModelConfig) -> BTreeMap<String, usize> {
        let model = FoundationModel::new(
            config,
            FoundationTargetNormalizationConfig::default(),
            vec!["unknown".into()],
            Device::Cpu,
        )
        .unwrap();
        let mut groups = BTreeMap::new();
        for (name, var) in model.varmap().data().lock().unwrap().iter() {
            let group = if name.contains("specialists.") {
                let rest = &name[name.find("specialists.").unwrap() + 12..];
                format!("specialists.{}", rest.split('.').next().unwrap())
            } else {
                name.split('.').take(2).collect::<Vec<_>>().join(".")
            };
            *groups.entry(group).or_insert(0) += var.elem_count();
        }
        groups
    }

    /// v2 compact student: half the specialist blocks and half the inverse layers.
    /// Layer-count reductions keep every remaining tensor shape-compatible with the teacher.
    pub(crate) fn compact_v2_config() -> FoundationModelConfig {
        let mut config = FoundationModelConfig::default();
        config.peptide.graph_layers = 3;
        config.peptide.transformer_layers = 4;
        config.specialists.ms2_context_layers = 1;
        config.specialists.ms2_fragment_layers = 1;
        config.specialists.mobility_layers = 1;
        config.inverse.spectrum_layers = 3;
        config.inverse.decoder_layers = 3;
        config
    }

    #[test]
    fn compact_specialists_and_inverse_shrink_parameter_count() {
        let teacher = parameter_breakdown(FoundationModelConfig::default());
        let mut v1 = FoundationModelConfig::default();
        v1.peptide.graph_layers = 3;
        v1.peptide.transformer_layers = 4;
        let v1 = parameter_breakdown(v1);
        let v2 = parameter_breakdown(compact_v2_config());
        let total = |g: &BTreeMap<String, usize>| g.values().sum::<usize>();
        let specialists = |g: &BTreeMap<String, usize>| {
            g.iter()
                .filter(|(k, _)| k.starts_with("specialists."))
                .map(|(_, v)| v)
                .sum::<usize>()
        };
        for (group, count) in &v2 {
            println!(
                "PARAMS\t{group}\tteacher={}\tv1={}\tv2={count}",
                teacher.get(group).copied().unwrap_or(0),
                v1.get(group).copied().unwrap_or(0)
            );
        }
        println!(
            "PARAMS\tTOTAL\tteacher={}\tv1={}\tv2={}",
            total(&teacher),
            total(&v1),
            total(&v2)
        );
        assert!(specialists(&v2) * 2 <= specialists(&v1) + 1_000_000);
        assert!(total(&v2) < total(&v1));
    }

    /// v3 feasibility candidate: halve the remaining peptide interaction depth while
    /// retaining every width and all v2 specialist/inverse settings.
    pub(crate) fn compact_v3_config() -> FoundationModelConfig {
        let mut config = compact_v2_config();
        config.peptide.graph_layers = 2;
        config.peptide.transformer_layers = 2;
        config
    }

    /// v4 compact candidate: retain both forward and inverse paths while using
    /// the requested narrow inverse width/depth. The peptide path stays at v3
    /// widths so forward-head and encoder warm starts remain shape-compatible.
    pub(crate) fn compact_v4_config() -> FoundationModelConfig {
        let mut config = compact_v3_config();
        config.inverse.model_dim = 128;
        config.inverse.num_attention_heads = 8;
        config.inverse.feed_forward_dim = 512;
        config.inverse.spectrum_layers = 2;
        config.inverse.decoder_layers = 2;
        config
    }

    #[test]
    fn compact_v4_requested_inverse_shape_and_parameter_count() {
        let v3 = parameter_breakdown(compact_v3_config());
        let v4 = parameter_breakdown(compact_v4_config());
        let total = |g: &BTreeMap<String, usize>| g.values().sum::<usize>();
        for (group, count) in &v4 {
            println!(
                "PARAMS\\tV4_GROUP\\t{group}\\tv3={}\\tv4={count}",
                v3.get(group).copied().unwrap_or(0)
            );
        }
        println!(
            "PARAMS\\tV4_CANDIDATE\\ttotal_v3={}\\ttotal_v4={}",
            total(&v3),
            total(&v4)
        );
        assert_eq!(compact_v4_config().inverse.model_dim, 128);
        assert_eq!(compact_v4_config().inverse.feed_forward_dim, 512);
        assert_eq!(compact_v4_config().inverse.spectrum_layers, 2);
        assert_eq!(compact_v4_config().inverse.decoder_layers, 2);
        assert!(total(&v4) < total(&v3));
    }

    #[test]
    fn compact_v3_encoder_reduction_has_shape_compatible_widths() {
        let v2 = parameter_breakdown(compact_v2_config());
        let v3 = parameter_breakdown(compact_v3_config());
        let total = |g: &BTreeMap<String, usize>| g.values().sum::<usize>();
        let v2_total = total(&v2);
        let v3_total = total(&v3);
        println!(
            "PARAMS\\tV3_CANDIDATE\\ttotal_v2={}\\ttotal_v3={}\\tencoder_v2={}\\tencoder_v3={}",
            v2_total,
            v3_total,
            v2.get("peptide.encoder").copied().unwrap_or(0),
            v3.get("peptide.encoder").copied().unwrap_or(0)
        );
        assert_eq!(
            compact_v3_config().peptide.model_dim,
            compact_v2_config().peptide.model_dim
        );
        assert_eq!(
            compact_v3_config().peptide.transformer_ff_dim,
            compact_v2_config().peptide.transformer_ff_dim
        );
        assert!(v3_total < v2_total);
        assert!(
            v3.get("peptide.encoder").copied().unwrap_or(0)
                < v2.get("peptide.encoder").copied().unwrap_or(0)
        );
    }

    #[test]
    fn compact_v3_fixture_uses_canonical_64x24x12_input_shape() {
        let config = compact_v3_config();
        assert_eq!(
            [
                config.peptide.max_sequence_len,
                config.peptide.max_atoms_per_residue,
                config.peptide.atom_feature_dim,
            ],
            crate::foundation::FOUNDATION_V3_FIXTURE_SHAPE
        );
    }

    #[test]
    fn default_model_is_deep_and_cross_modal_dimensions_are_valid() {
        let config = FoundationModelConfig::default();
        config.validate().unwrap();
        assert_eq!(config.peptide.model_dim, 320);
        assert_eq!(config.peptide.transformer_layers, 8);
        assert_eq!(
            config.peptide_backbone,
            FoundationPeptideBackbone::ResiduePairTaskTokens
        );
        assert_eq!(config.inverse.model_dim, 320);
        assert_eq!(config.inverse.decoder_layers, 6);
    }

    #[test]
    fn historical_model_config_without_backbone_defaults_to_residue_transformer() {
        let mut value = serde_yaml::to_value(FoundationModelConfig::default()).unwrap();
        value
            .as_mapping_mut()
            .unwrap()
            .remove(&serde_yaml::Value::String("peptide_backbone".into()));
        let restored: FoundationModelConfig = serde_yaml::from_value(value).unwrap();
        assert_eq!(
            restored.peptide_backbone,
            FoundationPeptideBackbone::ResidueTransformer
        );
    }

    #[test]
    fn historical_model_config_without_specialists_keeps_old_parameter_tree() {
        let mut value = serde_yaml::to_value(FoundationModelConfig::default()).unwrap();
        value
            .as_mapping_mut()
            .unwrap()
            .remove(&serde_yaml::Value::String("specialists".into()));
        let restored: FoundationModelConfig = serde_yaml::from_value(value).unwrap();
        assert!(!restored.specialists.enabled);
        assert!(!restored.specialists.rt);
        assert!(!restored.specialists.ms2);
        assert!(!restored.specialists.mobility_ccs);
    }

    #[test]
    fn native_ms2_blend_is_new_default_but_missing_field_keeps_old_checkpoint_mode() {
        let defaults = FoundationSpecialistConfig::default();
        assert!(defaults.ms2);
        assert!(defaults.ms2_residual_blend);
        let mut value = serde_yaml::to_value(defaults).unwrap();
        value
            .as_mapping_mut()
            .unwrap()
            .remove(&serde_yaml::Value::String("ms2_residual_blend".into()));
        let old: FoundationSpecialistConfig = serde_yaml::from_value(value).unwrap();
        assert!(old.ms2);
        assert!(!old.ms2_residual_blend);
    }

    #[test]
    fn missing_auxiliary_heads_preserves_older_checkpoint_parameter_tree() {
        let defaults = FoundationModelConfig::default();
        assert!(defaults.auxiliary_supervision_heads);
        let mut value = serde_yaml::to_value(defaults).unwrap();
        value
            .as_mapping_mut()
            .unwrap()
            .remove(&serde_yaml::Value::String(
                "auxiliary_supervision_heads".into(),
            ));
        let legacy: FoundationModelConfig = serde_yaml::from_value(value).unwrap();
        assert!(!legacy.auxiliary_supervision_heads);
    }

    #[test]
    fn missing_rt_objective_keeps_source_native_target_and_harmonized_is_opt_in() {
        let mut value = serde_yaml::to_value(FoundationModelConfig::default()).unwrap();
        value
            .as_mapping_mut()
            .unwrap()
            .remove(&serde_yaml::Value::String("rt_objective".into()));
        let legacy: FoundationModelConfig = serde_yaml::from_value(value).unwrap();
        assert_eq!(
            legacy.rt_objective,
            RetentionTimeObjective::IntrinsicAndObserved
        );
        let labels = super::super::data::RetentionTimeLabels {
            normalized: Some(40.0),
            harmonized: Some(50.0),
            observed_seconds: Some(1800.0),
        };
        assert_eq!(legacy.rt_objective.target(&labels), Some(40.0));
        assert_eq!(
            RetentionTimeObjective::Harmonized.target(&labels),
            Some(50.0)
        );
        let harmonized: FoundationModelConfig =
            serde_yaml::from_str("rt_objective: Harmonized").unwrap();
        assert_eq!(harmonized.rt_objective, RetentionTimeObjective::Harmonized);
    }

    #[test]
    fn rt_objective_override_requires_full_model_block() {
        // A partial block falls back to legacy field defaults (different architecture).
        let partial: FoundationModelConfig =
            serde_yaml::from_str("rt_objective: Harmonized").unwrap();
        assert_ne!(
            partial.peptide_backbone,
            FoundationModelConfig::default().peptide_backbone
        );
        // The full default block with only rt_objective changed keeps the architecture.
        let mut value = serde_yaml::to_value(FoundationModelConfig::default()).unwrap();
        value.as_mapping_mut().unwrap().insert(
            serde_yaml::Value::String("rt_objective".into()),
            serde_yaml::Value::String("Harmonized".into()),
        );
        let full: FoundationModelConfig = serde_yaml::from_value(value).unwrap();
        let mut expected = FoundationModelConfig::default();
        expected.rt_objective = RetentionTimeObjective::Harmonized;
        assert_eq!(full, expected);
    }

    #[test]
    fn greedy_token_filter_enforces_basic_peptide_grammar() {
        assert!(!token_allowed(FOUNDATION_DIFFUSION_EOS, false, false));
        assert!(token_allowed(
            FOUNDATION_DIFFUSION_OPEN_NTERM_MOD,
            false,
            false
        ));
        assert!(!token_allowed(
            FOUNDATION_DIFFUSION_OPEN_NTERM_MOD,
            true,
            false
        ));
        assert!(token_allowed(FOUNDATION_DIFFUSION_EOS, true, false));
        assert!(!token_allowed(3, true, true));
    }

    /// Greedy decoding re-runs the decoder on a growing compact prefix. Each
    /// step must reproduce the teacher-forced next-token logits and PTM mass
    /// at the same position, otherwise free generation diverges from the
    /// objective that training optimizes.
    #[test]
    fn incremental_prefix_matches_teacher_forced_logits() {
        use super::super::data::{
            FragmentTarget, ObservedSpectrumPeak, RetentionTimeLabels, TrainingContext,
        };
        use super::super::featurize::FoundationModification;

        let mut config = FoundationModelConfig::default();
        config.peptide = FoundationConfig {
            max_sequence_len: 16,
            graph_hidden_dim: 16,
            graph_layers: 1,
            model_dim: 32,
            num_attention_heads: 4,
            transformer_ff_dim: 64,
            transformer_layers: 1,
            contrastive_dim: 16,
            dropout: 0.0,
            ..config.peptide.clone()
        };
        config.inverse.model_dim = 32;
        config.inverse.num_attention_heads = 4;
        config.inverse.feed_forward_dim = 64;
        config.inverse.spectrum_layers = 1;
        config.inverse.decoder_layers = 2;
        config.inverse.dropout = 0.0;
        let model = FoundationModel::new(
            config,
            FoundationTargetNormalizationConfig::default(),
            Vec::new(),
            Device::Cpu,
        )
        .unwrap();

        let mut peptidoform = PeptidoformInput::unmodified("PEPMTIDEK");
        peptidoform
            .modifications
            .push(FoundationModification::mass_delta(3, 15.9949));
        let record = FoundationTrainingRecord {
            peptidoform: peptidoform.clone(),
            retention_time: RetentionTimeLabels::default(),
            ccs: None,
            fragments: Vec::<FragmentTarget>::new(),
            observed_spectrum_peaks: [175.119f32, 304.161, 401.214, 548.249, 663.276]
                .iter()
                .zip([0.3f32, 1.0, 0.6, 0.8, 0.2])
                .map(|(&mz, intensity)| ObservedSpectrumPeak { mz, intensity })
                .collect(),
            context: TrainingContext {
                charge: Some(2),
                precursor_mz: Some(532.26),
                nce: Some(27.0),
                ..TrainingContext::default()
            },
            run_id: None,
        };

        let device = Device::Cpu;
        let spectrum = FoundationSpectrum::from_training_record(&record).unwrap();
        let spectrum = model
            .spectrum_collator
            .collate(&[spectrum], &device)
            .unwrap();
        let peptide = model
            .peptide_collator
            .collate(std::slice::from_ref(&record), &device, 0)
            .unwrap();
        let causal = model
            .causal_collator
            .collate(&[peptidoform.clone()], &device)
            .unwrap();
        let teacher = model
            .inverse
            .forward_t(&causal.input, &spectrum, &peptide.context, false)
            .unwrap();
        let teacher_logits = teacher.token_logits.squeeze(0).unwrap();
        let teacher_mass = model
            .inverse
            .open_ptm_mass_prediction(&teacher)
            .unwrap()
            .unwrap()
            .squeeze(0)
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();

        let row = FoundationDiffusionVocabulary
            .encode_open_ptm(
                &peptidoform,
                model.config.inverse.max_tokens,
                FOUNDATION_OPEN_PTM_MASS_SCALE_DA,
            )
            .unwrap();
        let active = row
            .tokens
            .iter()
            .position(|&token| token == FOUNDATION_DIFFUSION_EOS)
            .unwrap()
            + 1;
        assert!(
            row.modification_mask[..active].iter().any(|&m| m > 0.0),
            "test peptide must exercise an open-PTM token"
        );

        let context = model
            .inverse
            .prepare_context(&spectrum, &peptide.context, false)
            .unwrap();
        for step in 0..active {
            let input = compact_open_prefix(
                &row.tokens[..step],
                &row.modification_mass_scaled[..step],
                &device,
            )
            .unwrap();
            let output = model
                .inverse
                .forward_t_with_context(&input, &context, false)
                .unwrap();
            let incremental = output
                .token_logits
                .narrow(1, step, 1)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            let expected = teacher_logits.get(step).unwrap().to_vec1::<f32>().unwrap();
            let max_diff = incremental
                .iter()
                .zip(&expected)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1.0e-4,
                "step {step}: incremental logits differ from teacher forcing by {max_diff}"
            );

            let mass = model
                .inverse
                .open_ptm_mass_prediction(&output)
                .unwrap()
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap()[step];
            assert!(
                (mass - teacher_mass[step]).abs() < 1.0e-4,
                "step {step}: incremental PTM mass {mass} differs from teacher {}",
                teacher_mass[step]
            );
        }
    }

    #[test]
    fn inverse_decode_config_default_is_greedy() {
        let decode = FoundationInverseDecodeConfig::default();
        assert!(decode.is_greedy());
        assert_eq!(decode.beam_width, 1);
        assert!(!decode.enforce_precursor_mass);

        assert!(!FoundationInverseDecodeConfig {
            beam_width: 8,
            ..FoundationInverseDecodeConfig::default()
        }
        .is_greedy());
        assert!(!FoundationInverseDecodeConfig {
            enforce_precursor_mass: true,
            ..FoundationInverseDecodeConfig::default()
        }
        .is_greedy());
        assert!(!FoundationInverseDecodeConfig {
            min_residues: 3,
            ..FoundationInverseDecodeConfig::default()
        }
        .is_greedy());
    }

    #[test]
    fn inverse_decode_config_missing_field_deserializes_to_greedy() {
        // Older training configs omit `inverse_decode`; it must default to greedy.
        let decode: FoundationInverseDecodeConfig = serde_yaml::from_str("{}").unwrap();
        assert_eq!(decode, FoundationInverseDecodeConfig::default());
        assert!(decode.is_greedy());
    }

    #[test]
    fn beam_gate_helpers_match_definitions() {
        // Length normalization divides log-prob by residues^power.
        assert!((inverse_length_normalized_score(-6.0, 3, 1.0) - -2.0).abs() < 1e-12);
        assert!((inverse_length_normalized_score(-6.0, 3, 0.0) - -6.0).abs() < 1e-12);
        // Zero residues must not divide by zero.
        assert!(inverse_length_normalized_score(-6.0, 0, 1.0).is_finite());
        // EOS mass gate is a closed tolerance window; overshoot is strictly above.
        assert!(inverse_eos_mass_consistent(1000.0, 1000.02, 0.03));
        assert!(!inverse_eos_mass_consistent(1000.0, 1000.5, 0.03));
        assert!(inverse_mass_overshoots(1000.1, 1000.0, 0.05));
        assert!(!inverse_mass_overshoots(1000.04, 1000.0, 0.05));
    }

    fn tiny_inverse_model() -> FoundationModel {
        let mut config = FoundationModelConfig::default();
        config.peptide = FoundationConfig {
            max_sequence_len: 16,
            graph_hidden_dim: 16,
            graph_layers: 1,
            model_dim: 32,
            num_attention_heads: 4,
            transformer_ff_dim: 64,
            transformer_layers: 1,
            contrastive_dim: 16,
            dropout: 0.0,
            ..config.peptide.clone()
        };
        config.inverse.model_dim = 32;
        config.inverse.num_attention_heads = 4;
        config.inverse.feed_forward_dim = 64;
        config.inverse.spectrum_layers = 1;
        config.inverse.decoder_layers = 2;
        config.inverse.dropout = 0.0;
        FoundationModel::new(
            config,
            FoundationTargetNormalizationConfig::default(),
            Vec::new(),
            Device::Cpu,
        )
        .unwrap()
    }

    fn tiny_inverse_record() -> FoundationTrainingRecord {
        use super::super::data::{ObservedSpectrumPeak, RetentionTimeLabels, TrainingContext};
        FoundationTrainingRecord {
            peptidoform: PeptidoformInput::unmodified("PEPTIDEK"),
            retention_time: RetentionTimeLabels::default(),
            ccs: None,
            fragments: Vec::new(),
            observed_spectrum_peaks: [175.119f32, 304.161, 401.214, 548.249, 663.276]
                .iter()
                .zip([0.3f32, 1.0, 0.6, 0.8, 0.2])
                .map(|(&mz, intensity)| ObservedSpectrumPeak { mz, intensity })
                .collect(),
            context: TrainingContext {
                charge: Some(2),
                precursor_mz: Some(532.26),
                nce: Some(27.0),
                ..TrainingContext::default()
            },
            run_id: None,
        }
    }

    #[test]
    fn beam_decode_enforces_min_residues_and_mass_window() {
        let mut model = tiny_inverse_model();
        let record = tiny_inverse_record();
        let charge = record.context.charge.unwrap();
        let precursor_mz = record.context.precursor_mz.unwrap();
        let target = foundation_precursor_neutral_mass(f64::from(precursor_mz), charge).unwrap();

        // A permissive mass window keeps the gate active while leaving EOS reachable
        // under random weights, so a candidate is produced; the gate then guarantees
        // the returned mass lands inside the window and honors the length floor.
        let tolerance = 400.0;
        let min_residues = 3;
        model.set_inverse_decode(FoundationInverseDecodeConfig {
            beam_width: 8,
            enforce_precursor_mass: true,
            mass_tolerance_da: tolerance,
            min_residues,
            length_normalization_power: 1.0,
            max_candidates: 8,
        });
        let generated = model
            .generate_peptide(&record)
            .expect("beam decode produced no candidate");
        assert!(
            generated.sequence.chars().count() >= min_residues,
            "beam decode must honor the minimum-residue floor, got {:?}",
            generated.sequence
        );
        let mass = foundation_peptidoform_neutral_mass(&generated).unwrap();
        assert!(
            inverse_eos_mass_consistent(mass, target, tolerance + 1e-6),
            "beam decode mass {mass} must fall inside the precursor window around {target}"
        );
    }

    #[test]
    fn inverse_scheduled_sampling_zero_probability_matches_teacher_forcing() {
        let model = tiny_inverse_model();
        let record = tiny_inverse_record();
        let device = Device::Cpu;
        let spectrum = model
            .spectrum_collator
            .collate(
                &[FoundationSpectrum::from_training_record(&record).unwrap()],
                &device,
            )
            .unwrap();
        let peptide = model
            .peptide_collator
            .collate(std::slice::from_ref(&record), &device, 0)
            .unwrap();
        let causal = model
            .causal_collator
            .collate(&[record.peptidoform.clone()], &device)
            .unwrap();
        let teacher = model
            .inverse_forward_t(&causal, &spectrum, &peptide.context, false)
            .unwrap();

        // Zero substitution probability must reproduce teacher forcing exactly
        // (dropout is disabled), proving the prefix shift/reconstruction is faithful.
        let unchanged = model
            .inverse_scheduled_sampling_forward(&causal, &spectrum, &peptide.context, &teacher, 0.0, 7)
            .unwrap();
        let teacher_logits = teacher.token_logits.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let unchanged_logits = unchanged
            .token_logits
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let max_diff = teacher_logits
            .iter()
            .zip(&unchanged_logits)
            .map(|(left, right)| (left - right).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1.0e-5,
            "zero-probability scheduled sampling must equal teacher forcing, got {max_diff}"
        );

        // Full substitution must still run end-to-end, keep the logits shape, and
        // stay finite (grammar-safe residue swaps never corrupt the prefix).
        let perturbed = model
            .inverse_scheduled_sampling_forward(&causal, &spectrum, &peptide.context, &teacher, 1.0, 11)
            .unwrap();
        assert_eq!(perturbed.token_logits.dims(), teacher.token_logits.dims());
        assert!(perturbed
            .token_logits
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
            .iter()
            .all(|value| value.is_finite()));
    }
}
