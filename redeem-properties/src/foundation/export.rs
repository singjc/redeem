//! Metadata and compatibility boundary for exporting the Foundation forward path.
//!
//! Graph construction remains owned by the local Candle ONNX exporter. This module keeps
//! the deployment contract independent of that implementation and rejects incompatible
//! requests before a graph is built.

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};

use super::{FoundationCheckpointMetadata, FoundationModelConfig};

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

/// Deployment metadata consumed by the local Candle ONNX exporter and downstream runtimes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FoundationExportManifest {
    pub schema_version: u32,
    pub model_family: String,
    pub backend: String,
    pub sequence_length: usize,
    pub atoms_per_residue: usize,
    pub atom_feature_dim: usize,
    pub instrument_vocabulary_size: usize,
    pub input_names: Vec<String>,
    pub output_names: Vec<String>,
}

impl FoundationExportManifest {
    pub fn for_model(config: &FoundationModelConfig) -> Self {
        Self {
            schema_version: FOUNDATION_EXPORT_SCHEMA_VERSION,
            model_family: FOUNDATION_EXPORT_MODEL_FAMILY.to_string(),
            backend: FOUNDATION_EXPORT_BACKEND.to_string(),
            sequence_length: config.peptide.max_sequence_len,
            atoms_per_residue: config.peptide.max_atoms_per_residue,
            atom_feature_dim: config.peptide.atom_feature_dim,
            instrument_vocabulary_size: config.peptide.instrument_vocab_size,
            input_names: INPUT_NAMES.iter().map(|name| (*name).to_string()).collect(),
            output_names: OUTPUT_NAMES
                .iter()
                .map(|name| (*name).to_string())
                .collect(),
        }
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
    #[test]
    fn rejects_tensor_contract_changes() {
        let mut manifest = FoundationExportManifest::for_model(&metadata().model);
        manifest.output_names[0] = "prediction".to_string();
        let error = manifest.validate_against(&metadata()).unwrap_err();
        assert!(error.to_string().contains("tensor names"));
    }
}
