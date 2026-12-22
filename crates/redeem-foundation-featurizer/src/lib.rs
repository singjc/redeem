//! Slim, model/export-independent Foundation chemistry and tensor featurization.
//! This crate intentionally contains no model, ONNX, download, or training dependencies.

pub use redeem_core::chemistry;
mod featurize;

pub use chemistry::{
    common_unimod_definition, exact_graph_modification, exact_graph_modification_at,
    unimod_requires_exact_graph, AtomIsotope, ElementalComposition, ExactGraphModification,
    FoundationModificationDefinition, ModificationAttachmentSite, ResidueModificationRequest,
};
#[cfg(feature = "candle")]
pub use featurize::FoundationBatch;
pub use featurize::{
    exact_graph_modification_for, residue_token_id, FeaturizerError, FoundationModification,
    FoundationModificationSite, FoundationTensorBatch, PeptideGraphFeaturizer, PeptidoformInput,
    PrecursorContext,
};

/// Shape-only configuration required by the graph featurizer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FoundationFeaturizerConfig {
    pub max_sequence_len: usize,
    pub max_atoms_per_residue: usize,
    pub atom_feature_dim: usize,
}

impl Default for FoundationFeaturizerConfig {
    fn default() -> Self {
        Self {
            max_sequence_len: 64,
            max_atoms_per_residue: 24,
            atom_feature_dim: 12,
        }
    }
}

impl FoundationFeaturizerConfig {
    pub fn validate(&self) -> Result<(), String> {
        if self.max_sequence_len < 2 {
            return Err("max_sequence_len must be at least 2".into());
        }
        if self.max_atoms_per_residue < 4 {
            return Err("max_atoms_per_residue must be at least 4".into());
        }
        if self.atom_feature_dim != chemistry::ATOM_FEATURE_DIM {
            return Err(format!(
                "atom_feature_dim must be {}",
                chemistry::ATOM_FEATURE_DIM
            ));
        }
        Ok(())
    }
}
