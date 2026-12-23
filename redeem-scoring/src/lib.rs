//! Native rescoring engine: the Percolator algorithm (Käll et al., Nat. Methods 2007;4:923-925,
//! https://doi.org/10.1038/nmeth1113) run in process. A linear SVM is trained semi-supervised on
//! target and decoy PSMs with cross-validation, and its scores give q-values and PEPs. The engine
//! tracks upstream Percolator master (https://github.com/percolator/percolator, commit
//! a9783ee8) and writes Percolator's result files.

pub mod args;
pub mod cv;
pub mod direction;
pub mod folds;
pub mod hash;
pub mod lda;
pub mod learn;
pub mod learner;
pub mod merge;
pub mod normalize;
pub mod pin;
pub mod rescore;
pub mod run;
pub mod scores;
pub mod svm;
pub mod text;
pub mod write;

use crate::learn::{budget, codec, pep, pread, store};

pub use crate::learn::RowId;

pub use budget::{Budget, Reservation};
pub use cv::{train, CvConfig, CvResult};
pub use direction::init_direction;
pub use folds::{fold_groups, folds_by_precursor, folds_by_spectrum};
pub use lda::{Lda, LdaModel};
pub use learn::learner::Learner;
pub use learner::{Svm, SvmModel};
pub use merge::{merge_folds, normalize_fold_scores, MIN_FOLD_DECOYS};
pub use normalize::{raw_weights, score, stdv, Norm};
pub use pep::{estimate_pi0, pep_from_q, too_good_separation};
pub use pin::{read_pin, sequence_key, MemLimit, Pin, RowMeta, Sizing};
pub use rescore::{rescore, RescoreConfig, Scored};
pub use run::{percolate, run, Percolated, PercolatorConfig};
pub use scores::{count_at, mix_max_q, tdc_q, tdc_winners, training_sets};
pub use store::Store;
pub use svm::{l2_svm_mfn, MfnOpts, Rows};
pub use text::{RowText, Texts};
pub use write::{fmt_fixed, fmt_g, write_results, write_weights, Results};

/// Cross-validation folds of a rescoring run, as in Percolator: each fold's rows are scored by
/// a model trained on the other folds.
pub const FOLDS: usize = 3;

/// Largest seed `--seed` accepts, as in Percolator; seeds run from 1 to it.
pub const MAX_SEED: u64 = 20000;
