//! Foundation peptide graph featurization. The single implementation lives in the
//! slim `redeem-foundation-featurizer` crate so training, inference, and external
//! hosts can never drift apart.

pub use redeem_foundation_featurizer::{
    exact_graph_modification_for, residue_token_id, FeaturizerError, FoundationBatch,
    FoundationFeaturizerConfig, FoundationModification, FoundationModificationSite,
    FoundationTensorBatch, PeptideGraphFeaturizer, PeptidoformInput, PrecursorContext,
};
