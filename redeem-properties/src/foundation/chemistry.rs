//! Lightweight molecular-graph chemistry used by the peptide foundation model.
//!
//! This is the single canonical implementation shared with the slim
//! `redeem-foundation-featurizer` crate, so training, inference, and adapter
//! featurization can never drift apart chemically.

pub use redeem_foundation_featurizer::chemistry::*;
