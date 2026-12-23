//! Native rescoring engine: the Percolator algorithm (Käll et al., Nat. Methods 2007;4:923-925,
//! https://doi.org/10.1038/nmeth1113) run in process. A linear SVM is trained semi-supervised on
//! target and decoy PSMs with cross-validation, and its scores give q-values and PEPs. The engine
//! tracks upstream Percolator master (https://github.com/percolator/percolator, commit
//! a9783ee8) and writes Percolator's result files.

pub mod io;
pub mod learn;
pub mod memory;
pub mod models;
pub mod percolator;
pub mod rescore;
pub mod stats;

use crate::memory::budget;

pub use crate::learn::learner::Learner;
pub use budget::{Budget, Reservation};
pub use io::pin::{read_pin, sequence_key, MemLimit, Pin, RowMeta, Sizing};
pub use io::text::{RowText, Texts};
pub use io::write::{fmt_fixed, fmt_g, write_results, write_weights, Results};
pub use memory::normalize::{raw_weights, score, stdv, Norm};
pub use memory::store::Store;
pub use models::gbdt::{Gbdt, GbdtModel};
pub use models::lda::{Lda, LdaModel};
pub use models::svm::solver::{l2_svm_mfn, MfnOpts, Rows};
pub use models::svm::{Svm, SvmModel};
pub use percolator::cv::{train, CvConfig, CvResult};
pub use percolator::direction::init_direction;
pub use percolator::folds::{fold_groups, folds_by_precursor, folds_by_spectrum};
pub use percolator::merge::{merge_folds, normalize_fold_scores, MIN_FOLD_DECOYS};
pub use percolator::{percolate, run, Percolated, PercolatorConfig};
pub use rescore::{rescore, RescoreConfig, Scored};
pub use stats::pep::{estimate_pi0, pep_from_q, too_good_separation};
pub use stats::scores::{count_at, mix_max_q, tdc_q, tdc_winners, training_sets};
pub use stats::tdc::descending_order;

/// Cross-validation folds of a rescoring run, as in Percolator.
pub const FOLDS: usize = 3;

/// Largest seed `--seed` accepts, as in Percolator; seeds run from 1 to it.
pub const MAX_SEED: u64 = 20000;

/// A PSM's row number in the PIN.
pub type RowId = u32;
