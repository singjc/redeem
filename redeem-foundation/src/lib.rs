//! Production foundation-model surface.
//!
//! [`Model`] is the stable train-from-scratch and inference path for the
//! joint forward/inverse model. Historical checkpoint implementations remain
//! private compatibility details.

pub mod acquisition_context;
pub mod andes;
mod auxiliary_supervision;
pub mod batch_prediction;
pub mod causal;
pub mod ccs_alignment;
pub mod ccs_physics;
pub mod chemistry;
pub mod collate;
pub mod config;
pub mod corpus;
pub mod data;
pub mod dataset;
pub mod diffusion;
pub mod distill;
pub mod epoch_sampling;
pub mod experiment;
pub mod export;
pub mod featurize;
pub mod fragment_likelihood;
pub mod fragment_relation;
pub mod identifier_api;
pub mod identifier_batch;
pub mod identifier_core;
pub mod layers;
pub mod loss;
pub mod metadata;
mod mobility_consensus;
pub mod model;
pub mod msp;
pub mod normalization;
#[cfg(feature = "onnx-export")]
pub mod onnx;
mod pair_encoder;
pub mod rng;
pub mod rt_harmonization;
pub mod runtime;
pub mod spectrum;
pub mod split;
pub mod telemetry;
pub mod training;

pub use andes::{peptidoform_from_andes_form, AndesFoundationBridgeError, AndesPeptideForm};

pub use ccs_physics::{
    ccs_physics_features, ccs_physics_features_from_values,
    evaluate_foundation_ccs_physics_baseline, fit_foundation_ccs_physics_baseline,
    fit_foundation_ccs_physics_baseline_source_weighted, predict_foundation_ccs_physics_native,
    CcsPhysicsFeatureSummary, CcsPhysicsFitConfig, CcsPhysicsFitResult, CcsPhysicsMetrics,
    CcsPhysicsSourceWeightSummary, CCS_PHYSICS_FEATURE_COUNT, CCS_PHYSICS_FEATURE_NAMES,
};

pub use chemistry::{
    common_unimod_definition, exact_graph_modification, exact_graph_modification_at,
    unimod_requires_exact_graph, AtomIsotope, ElementalComposition, ExactGraphModification,
    ModificationAttachmentSite, ModificationDefinition, ResidueModificationRequest,
};

pub use config::{
    CcsContextMode, CcsPhysicsBaselineConfig, Config, Ms2OutputActivation, MS2_SOFTPLUS_BETA,
    V3_FIXTURE_SHAPE,
};

pub use collate::{Collator, CollatorConfig, CorruptionConfig, TrainingBatch, TrainingViews};

pub use corpus::{
    load_foundation_corpus, Corpus, CorpusConfig, CorpusDelimiter, CorpusSourceFormat,
    CorpusSourceSpec, CorpusSourceSummary, RecordProvenance,
};

pub use data::{
    FragmentTarget, ObservedSpectrumPeak, RetentionTimeLabels, RetentionTimeObjective,
    TrainingContext, TrainingRecord,
};

pub use dataset::{
    parse_modified_peptide, CcsDerivationMode, Dataset, DatasetLoader,
    FragmentIntensityNormalization, InstrumentVocabulary, SchemaCollision, SchemaField,
    TableLoadReport, TableLoadStats, TableLoaderConfig, TableSchemaReport,
};

pub use diffusion::{
    diffusion_is_open_modification_token, diffusion_residue_ptm_valid, diffusion_token_mass_da,
    diffusion_token_residue, DiffusionConfig, DiffusionVocabulary,
    SpectrumConditionedDiffusionBlock, SpectrumEncoder, SpectrumEncoding,
    DIFFUSION_CARBAMIDOMETHYL, DIFFUSION_DEAMIDATED, DIFFUSION_EOS, DIFFUSION_FIRST_RESIDUE,
    DIFFUSION_MASK, DIFFUSION_NTERM_ACETYL, DIFFUSION_OPEN_CTERM_MOD, DIFFUSION_OPEN_NTERM_MOD,
    DIFFUSION_OPEN_RESIDUE_MOD, DIFFUSION_OXIDATION, DIFFUSION_PAD, DIFFUSION_PHOSPHO,
    DIFFUSION_RESIDUE_ACETYL, DIFFUSION_VOCAB_SIZE, OPEN_PTM_MASS_SCALE_DA, OPEN_PTM_VOCAB_SIZE,
};

pub use experiment::{
    build_foundation_benchmark_manifest, dataset_fingerprint, record_fingerprint, BenchmarkEntry,
    BenchmarkManifest, Partition, BENCHMARK_MANIFEST_VERSION,
};

pub use export::{
    prepare_foundation_forward_export, ExportManifest, ExportTargetNormalization,
    ExportTargetStandardization, EXPORT_BACKEND, EXPORT_MODEL_FAMILY,
    EXPORT_REGRESSION_OUTPUT_SPACE, EXPORT_SCHEMA_VERSION,
};
pub use featurize::{
    exact_graph_modification_for, FeaturizerError, FoundationBatch, FoundationFeaturizerConfig,
    FoundationTensorBatch, Modification, ModificationSite, PeptideGraphFeaturizer, Peptidoform,
    PrecursorContext,
};
#[cfg(feature = "onnx-export")]
pub use onnx::{
    build_foundation_atom_input_gemm_graph, build_foundation_atom_mask_graph,
    build_foundation_ccs_composed_graph, build_foundation_ccs_specialist_graph,
    build_foundation_contextual_task_tokens_graph, build_foundation_derived_pair_inputs_graph,
    build_foundation_forward_graph, build_foundation_forward_graph_from_tensors,
    build_foundation_graph_message_graph, build_foundation_graph_to_residue_pooling_graph,
    build_foundation_input_graph, build_foundation_masked_linear_residual_graph,
    build_foundation_ms2_composed_graph, build_foundation_ms2_specialist_head_graph,
    build_foundation_output_normalization_graph, build_foundation_pair_initialization_graph,
    build_foundation_pair_interaction_chain_graph, build_foundation_post_encoder_graph,
    build_foundation_residue_embedding_graph, build_foundation_rt_composed_graph,
    build_foundation_rt_head_graph, build_foundation_rt_specialist_graph,
    build_foundation_specialist_context_graph, export_foundation_atom_input_graph,
    export_foundation_forward_graph, ExportContext, ExportInitializers, ModelExport, TensorTable,
};

pub use fragment_likelihood::{
    fragment_likelihood_score, FragmentLikelihoodScore, FRAGMENT_LIKELIHOOD_ABS_TOLERANCE_DA,
    FRAGMENT_LIKELIHOOD_ARCHITECTURE, FRAGMENT_LIKELIHOOD_MAX_PEAKS, FRAGMENT_LIKELIHOOD_PPM,
    FRAGMENT_LIKELIHOOD_PRIMARY_SCORE,
};

pub use fragment_relation::{
    fragment_cleavage_geometry, fragment_relation_features, fragment_relation_legacy_log_prior,
    fragment_relation_validate_mass_geometry, FragmentCleavageGeometry, FragmentRelationBatch,
    FragmentRelationFeatureRows, PeptideSpectrumFragmentRelationEnergy,
    FRAGMENT_RELATION_ABS_TOLERANCE_DA, FRAGMENT_RELATION_ARCHITECTURE,
    FRAGMENT_RELATION_CANDIDATE_HIDDEN, FRAGMENT_RELATION_CORE_CHANNELS,
    FRAGMENT_RELATION_EXPLAINED_INTENSITY, FRAGMENT_RELATION_FEATURE_DIM, FRAGMENT_RELATION_HIDDEN,
    FRAGMENT_RELATION_MATCHED_OFFSET, FRAGMENT_RELATION_MAX_PEAKS, FRAGMENT_RELATION_OBJECTIVE,
    FRAGMENT_RELATION_PEAK_COVERAGE, FRAGMENT_RELATION_POOLED, FRAGMENT_RELATION_PPM,
};

pub use identifier_api::{
    PracticalIdentifierCatalog, PracticalIdentifierCatalogCandidate,
    PracticalIdentifierModification, PracticalIdentifierModificationSite, PracticalIdentifierPeak,
    PracticalIdentifierRequest, PracticalIdentifierResponse, PracticalIdentifierResultHit,
    PracticalIdentifierService, PRACTICAL_IDENTIFIER_API_SCHEMA, PRACTICAL_IDENTIFIER_API_VERSION,
    PRACTICAL_IDENTIFIER_DEFAULT_TOP_K,
};

pub use identifier_batch::{
    PracticalIdentifierBatchRequest, PracticalIdentifierBatchResponse,
    PracticalIdentifierBatchService, PracticalIdentifierSearchSpace,
    PracticalIdentifierSearchSpaceEntry, PRACTICAL_IDENTIFIER_BATCH_RESPONSE_SCHEMA,
    PRACTICAL_IDENTIFIER_BATCH_SCHEMA, PRACTICAL_IDENTIFIER_BATCH_VERSION,
    PRACTICAL_IDENTIFIER_SEARCH_SPACE_SCHEMA,
};

pub use identifier_core::{
    PracticalIdentifier, PracticalIdentifierBuildTimings, PracticalIdentifierCandidate,
    PracticalIdentifierHit, PRACTICAL_IDENTIFIER_ARCHITECTURE,
    PRACTICAL_IDENTIFIER_CANDIDATE_POLICY, PRACTICAL_IDENTIFIER_CANDIDATE_POOL,
    PRACTICAL_IDENTIFIER_SCORE, PRACTICAL_IDENTIFIER_VERSION,
};

pub use loss::{
    contrastive_info_nce_loss, ms2_loss, multi_task_loss, multi_task_loss_with_distillation,
    multi_task_loss_with_ms2_config, DistillationConfig, DistillationLosses, LossWeights, Losses,
    Ms2LossConfig, Ms2Losses, Targets, TeacherOutputs,
};

pub use metadata::{
    apply_source_metadata, MetadataApplicationStats, MetadataMergePolicy, SourceMetadata,
};

pub use model::{
    MultiTaskOutput, Output, PeptideFoundationEncoder, PeptideFoundationMultiTaskModel,
    PrecursorContextBatch,
};

pub use msp::{load_foundation_msp_reader, MspLoadReport};

pub use normalization::{
    RegressionNormalization, RegressionNormalizationStrategy, TargetNormalizationConfig,
};

pub use runtime::{
    blind_prediction_record, read_foundation_checkpoint_metadata, theoretical_precursor_mz,
    CheckpointMetadata, Model, ModelConfig, PeptideBackbone, RecordEmbeddings, RecordPrediction,
    SpecialistConfig,
};

pub use training::{
    load_foundation_records_from_run, load_foundation_records_from_run_partition,
    train_foundation_model, EpochLosses, EvaluationMetrics, TrainingConfig, TrainingStrategy,
    TrainingSummary,
};

pub use rt_harmonization::{
    apply_foundation_rt_harmonization, fit_foundation_rt_harmonization, rt_partition_consistency,
    RtCrossSourceConsistency, RtHarmonizationFitConfig, RtHarmonizationFitResult,
    RtHarmonizationTransform, RtSourceCalibrationSummary,
};

pub use spectrum::{
    diffusion_dataset_fingerprint, diffusion_record_fingerprint, Spectrum, SpectrumBatch,
    SpectrumCollator, SpectrumConfig, SpectrumPeak,
};

pub use split::{
    split_foundation_record_indices, split_foundation_records, split_group_key, SplitConfig,
    SplitIndices, SplitMode, SplitSummary,
};

// Stable production names; historical schema and provenance values remain unchanged.
pub use identifier_api::{
    PracticalIdentifierCatalog as FoundationIdentifierCatalog,
    PracticalIdentifierRequest as FoundationIdentifierRequest,
    PracticalIdentifierResponse as FoundationIdentifierResponse,
    PracticalIdentifierService as FoundationIdentifierService,
};
pub use identifier_batch::{
    PracticalIdentifierBatchRequest as FoundationIdentifierBatchRequest,
    PracticalIdentifierBatchResponse as FoundationIdentifierBatchResponse,
    PracticalIdentifierBatchService as FoundationIdentifierBatchService,
};
