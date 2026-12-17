//! Metadata and compatibility boundary for exporting the Foundation forward path.
//!
//! Graph construction remains owned by the local Candle ONNX exporter. This module keeps
//! the deployment contract independent of that implementation and rejects incompatible
//! requests before a graph is built.

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};

use super::normalization::FoundationRegressionNormalization;
use super::{
    FoundationCheckpointMetadata, FoundationModelConfig, FoundationTargetNormalizationConfig,
};

pub const FOUNDATION_EXPORT_SCHEMA_VERSION: u32 = 2;
pub const FOUNDATION_EXPORT_MODEL_FAMILY: &str = "redeem_foundation";
pub const FOUNDATION_EXPORT_BACKEND: &str = "onnx";

const INPUT_NAMES: [&str; 13] = [
    "atom_features",
    "adjacency",
    "atom_mask",
    "residue_ids",
    "residue_mask",
    "charge",
    "charge_present",
    "precursor_mz",
    "precursor_mz_present",
    "nce",
    "nce_present",
    "instrument_ids",
    "instrument_present",
];
const OUTPUT_NAMES: [&str; 3] = ["rt", "ccs", "ms2"];

/// Output space of the exported `rt` and `ccs` tensors.
///
/// The graph emits the specialists' train-standardized values. Native units are recovered as
/// `value * standard_deviation + mean` using [`FoundationExportManifest::target_normalization`].
pub const FOUNDATION_EXPORT_REGRESSION_OUTPUT_SPACE: &str = "train-standardized";

/// Resolved standardization for one regression output.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FoundationExportTargetStandardization {
    pub mean: f64,
    pub standard_deviation: f64,
}

/// Checkpoint target normalization needed to denormalize the exported `rt` and `ccs` outputs.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FoundationExportTargetNormalization {
    pub rt: FoundationExportTargetStandardization,
    pub ccs: FoundationExportTargetStandardization,
}

impl FoundationExportTargetNormalization {
    /// Read the active RT and CCS standardization, failing closed when either is unresolved.
    pub fn from_checkpoint(normalization: &FoundationTargetNormalizationConfig) -> Result<Self> {
        let resolve = |label: &str, target: &FoundationRegressionNormalization| {
            match (target.is_active(), target.mean, target.standard_deviation) {
                (true, Some(mean), Some(standard_deviation)) => {
                    Ok(FoundationExportTargetStandardization {
                        mean,
                        standard_deviation,
                    })
                }
                _ => bail!(
                    "foundation export requires a resolved train-standardize {label} target normalization (mean and standard deviation) in the checkpoint"
                ),
            }
        };
        Ok(Self {
            rt: resolve("rt", &normalization.rt)?,
            ccs: resolve("ccs", &normalization.ccs)?,
        })
    }
}

/// Deployment metadata consumed by the local Candle ONNX exporter and downstream runtimes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FoundationExportManifest {
    pub schema_version: u32,
    pub model_family: String,
    pub backend: String,
    pub sequence_length: usize,
    pub atoms_per_residue: usize,
    /// Maximum supported residue sequence length for dynamic-length exports.
    #[serde(default)]
    pub max_sequence_length: usize,
    /// Whether the exported graph accepts a symbolic residue sequence dimension.
    #[serde(default)]
    pub dynamic_sequence_length: bool,
    pub atom_feature_dim: usize,
    pub instrument_vocabulary_size: usize,
    pub input_names: Vec<String>,
    pub output_names: Vec<String>,
    /// Space of the `rt` and `ccs` outputs; see [`FOUNDATION_EXPORT_REGRESSION_OUTPUT_SPACE`].
    #[serde(default)]
    pub regression_output_space: String,
    /// Checkpoint RT/CCS standardization. Present on every checkpoint-backed export manifest.
    #[serde(default)]
    pub target_normalization: Option<FoundationExportTargetNormalization>,
    /// True when the checkpoint sets `model.peptide.charge_invariant_rt`.
    ///
    /// The exported `rt` output then has no numerical dependence on the eight precursor-context
    /// inputs (`charge` .. `instrument_present`): the RT token, global token and residue tokens
    /// cannot attend to the CCS/MS2 task tokens, and the RT specialist reads an all-zero
    /// context. A consumer may therefore compute RT once per peptidoform with any context row
    /// (all-absent is fine) and reuse it across charge states, running the graph per charge only
    /// for `ccs` and `ms2`. The graph itself is still one fused trunk+heads graph; see
    /// `docs/foundation_model.md` for the trunk/head split assessment. Omitted while `false`, so
    /// legacy manifests serialize unchanged.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub rt_precursor_context_invariant: bool,
}

impl FoundationExportManifest {
    pub fn for_model(config: &FoundationModelConfig) -> Self {
        Self {
            schema_version: FOUNDATION_EXPORT_SCHEMA_VERSION,
            model_family: FOUNDATION_EXPORT_MODEL_FAMILY.to_string(),
            backend: FOUNDATION_EXPORT_BACKEND.to_string(),
            sequence_length: config.peptide.max_sequence_len,
            max_sequence_length: config.peptide.max_sequence_len,
            dynamic_sequence_length: true,
            atoms_per_residue: config.peptide.max_atoms_per_residue,
            atom_feature_dim: config.peptide.atom_feature_dim,
            instrument_vocabulary_size: config.peptide.instrument_vocab_size,
            input_names: INPUT_NAMES.iter().map(|name| (*name).to_string()).collect(),
            output_names: OUTPUT_NAMES
                .iter()
                .map(|name| (*name).to_string())
                .collect(),
            regression_output_space: FOUNDATION_EXPORT_REGRESSION_OUTPUT_SPACE.to_string(),
            target_normalization: None,
            rt_precursor_context_invariant: config.peptide.charge_invariant_rt,
        }
    }

    /// Build the deployment manifest for a checkpoint, including the RT/CCS target
    /// normalization consumers need to denormalize outputs. Fails closed when it is missing.
    pub fn for_checkpoint(metadata: &FoundationCheckpointMetadata) -> Result<Self> {
        let mut manifest = Self::for_model(&metadata.model);
        manifest.target_normalization = Some(FoundationExportTargetNormalization::from_checkpoint(
            &metadata.target_normalization,
        )?);
        Ok(manifest)
    }

    pub fn validate_against(&self, metadata: &FoundationCheckpointMetadata) -> Result<()> {
        let expected = Self::for_model(&metadata.model);
        if self.schema_version != expected.schema_version {
            bail!(
                "unsupported foundation export schema {}; expected {}",
                self.schema_version,
                expected.schema_version
            );
        }
        if self.model_family != expected.model_family || self.backend != expected.backend {
            bail!("foundation export metadata does not describe the supported ONNX model family");
        }
        if self.sequence_length != expected.sequence_length {
            bail!(
                "foundation export sequence length {} does not match checkpoint {}",
                self.sequence_length,
                expected.sequence_length
            );
        }
        if self.instrument_vocabulary_size != expected.instrument_vocabulary_size {
            bail!(
                "foundation export instrument vocabulary size {} does not match checkpoint {}",
                self.instrument_vocabulary_size,
                expected.instrument_vocabulary_size
            );
        }
        if self.atoms_per_residue != expected.atoms_per_residue
            || self.atom_feature_dim != expected.atom_feature_dim
        {
            bail!("foundation export atom tensor dimensions do not match checkpoint");
        }
        if self.input_names != expected.input_names || self.output_names != expected.output_names {
            bail!("foundation export tensor names do not match the forward contract");
        }
        if self.regression_output_space != expected.regression_output_space {
            bail!(
                "foundation export regression output space `{}` does not match `{}`",
                self.regression_output_space,
                expected.regression_output_space
            );
        }
        if self.rt_precursor_context_invariant != expected.rt_precursor_context_invariant {
            bail!(
                "foundation export rt_precursor_context_invariant={} does not match checkpoint charge_invariant_rt={}",
                self.rt_precursor_context_invariant,
                expected.rt_precursor_context_invariant
            );
        }
        if let Some(recorded) = self.target_normalization {
            let checkpoint = FoundationExportTargetNormalization::from_checkpoint(
                &metadata.target_normalization,
            )?;
            if recorded != checkpoint {
                bail!("foundation export target normalization does not match checkpoint");
            }
        }
        Ok(())
    }
}

/// Generic exporter entry point for the current Foundation forward contract.
///
/// The returned manifest is the checked hand-off to the local Candle ONNX graph builder.
/// Keeping this step metadata-only avoids duplicating model execution or training code.
pub fn prepare_foundation_forward_export(
    metadata: &FoundationCheckpointMetadata,
) -> Result<FoundationExportManifest> {
    let manifest = FoundationExportManifest::for_model(&metadata.model);
    manifest.validate_against(metadata)?;
    Ok(manifest)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::foundation::{FoundationModelConfig, FoundationTargetNormalizationConfig};

    fn metadata() -> FoundationCheckpointMetadata {
        FoundationCheckpointMetadata::new(
            FoundationModelConfig::default(),
            FoundationTargetNormalizationConfig::default(),
            vec!["unknown".to_string()],
        )
    }

    #[test]
    fn prepares_manifest_from_checkpoint_metadata() {
        let manifest = prepare_foundation_forward_export(&metadata()).unwrap();
        assert_eq!(manifest.backend, FOUNDATION_EXPORT_BACKEND);
        assert_eq!(manifest.output_names, ["rt", "ccs", "ms2"]);
    }

    #[test]
    fn manifest_uses_native_batch_and_context_input_contract() {
        let manifest = FoundationExportManifest::for_model(&metadata().model);
        assert_eq!(
            manifest.input_names,
            [
                "atom_features",
                "adjacency",
                "atom_mask",
                "residue_ids",
                "residue_mask",
                "charge",
                "charge_present",
                "precursor_mz",
                "precursor_mz_present",
                "nce",
                "nce_present",
                "instrument_ids",
                "instrument_present",
            ]
        );
        assert_eq!(
            manifest.atoms_per_residue,
            metadata().model.peptide.max_atoms_per_residue
        );
        assert_eq!(
            manifest.atom_feature_dim,
            metadata().model.peptide.atom_feature_dim
        );
    }
    fn standardized_metadata() -> FoundationCheckpointMetadata {
        let mut metadata = metadata();
        for (target, mean, sd) in [
            (&mut metadata.target_normalization.rt, 51.75, 22.0),
            (&mut metadata.target_normalization.ccs, 458.4, 105.5),
        ] {
            target.strategy =
                crate::foundation::normalization::FoundationRegressionNormalizationStrategy::TrainStandardize;
            target.mean = Some(mean);
            target.standard_deviation = Some(sd);
            target.label_count = 10;
        }
        metadata
    }

    #[test]
    fn checkpoint_manifest_records_output_space_and_target_normalization() {
        let metadata = standardized_metadata();
        let manifest = FoundationExportManifest::for_checkpoint(&metadata).unwrap();
        assert_eq!(manifest.regression_output_space, "train-standardized");
        let norm = manifest.target_normalization.unwrap();
        assert_eq!((norm.rt.mean, norm.rt.standard_deviation), (51.75, 22.0));
        assert_eq!((norm.ccs.mean, norm.ccs.standard_deviation), (458.4, 105.5));
        manifest.validate_against(&metadata).unwrap();
        let yaml = serde_yaml::to_string(&manifest).unwrap();
        assert!(yaml.contains("target_normalization"));
    }

    #[test]
    fn checkpoint_manifest_fails_closed_without_target_normalization() {
        let error = FoundationExportManifest::for_checkpoint(&metadata()).unwrap_err();
        assert!(error.to_string().contains("rt target normalization"));
        let mut metadata = standardized_metadata();
        metadata.target_normalization.ccs.mean = None;
        metadata.target_normalization.ccs.standard_deviation = None;
        let error = FoundationExportManifest::for_checkpoint(&metadata).unwrap_err();
        assert!(error.to_string().contains("ccs target normalization"));
    }

    #[test]
    fn manifest_records_charge_invariant_rt_without_changing_legacy_yaml() {
        let legacy = standardized_metadata();
        let manifest = FoundationExportManifest::for_checkpoint(&legacy).unwrap();
        assert!(!manifest.rt_precursor_context_invariant);
        assert!(!serde_yaml::to_string(&manifest)
            .unwrap()
            .contains("rt_precursor_context_invariant"));

        let mut invariant = standardized_metadata();
        invariant.model.peptide.charge_invariant_rt = true;
        let manifest = FoundationExportManifest::for_checkpoint(&invariant).unwrap();
        assert!(manifest.rt_precursor_context_invariant);
        manifest.validate_against(&invariant).unwrap();
        let yaml = serde_yaml::to_string(&manifest).unwrap();
        assert!(yaml.contains("rt_precursor_context_invariant: true"));
        let error = manifest.validate_against(&legacy).unwrap_err();
        assert!(error.to_string().contains("rt_precursor_context_invariant"));
    }

    #[test]
    fn rejects_tensor_contract_changes() {
        let mut manifest = FoundationExportManifest::for_model(&metadata().model);
        manifest.output_names[0] = "prediction".to_string();
        let error = manifest.validate_against(&metadata()).unwrap_err();
        assert!(error.to_string().contains("tensor names"));
    }
}
