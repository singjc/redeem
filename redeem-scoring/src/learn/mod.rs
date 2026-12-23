//! Shared modelling core of the target-decoy learners: memory budgets, feature stores, the
//! normalised training matrix, fold maps, seeds, the cross-fit loop, and target-decoy and
//! k-decoy q-values and PEPs. Its clients are the PSM rescorer, the transfer model of
//! match-between-runs and the DIA learned score.

pub mod antitone;
pub mod budget;
pub mod codec;
pub mod cv;
pub mod folds;
pub mod format;
pub mod kdecoy;
pub mod learner;
pub mod matrix;
pub mod norm;
pub mod pep;
pub mod pread;
pub mod record;
pub mod sample;
pub mod seed;
pub mod store;
pub mod strata;
pub mod tdc;
pub mod train;
pub mod walk;

/// A PSM's row number in the PIN. A PIN holds fewer than 2^32 PSMs, so index lists that scale
/// with the PSM count store 4 bytes a row.
pub type RowId = u32;
