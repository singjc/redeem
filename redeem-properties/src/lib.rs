//! Peptide property prediction for mass spectrometry.
//!
//! Umbrella crate that keeps the published `redeem_properties` paths working:
//! the AlphaPeptDeep-compatible models live in [`redeem_peptdeep`] and the
//! Foundation model in [`redeem_foundation`].

pub use redeem_core as core;
pub use redeem_foundation as foundation;
pub use redeem_peptdeep::*;
