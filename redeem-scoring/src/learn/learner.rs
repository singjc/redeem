//! The interface of a cross-fitted target-decoy learner: fit a model on a fold's training
//! rows, optionally continued from the same fold's model of the previous round, and score
//! rows with it. The training loop in [`crate::learn::train`] runs every learner through it.

use std::fmt;

use crate::learn::train::Sample;

/// A learner the training loop can fit per fold, member and round.
pub trait Learner: Sync {
    type Model: Send + Sync + Clone;
    fn name(&self) -> &'static str;
    /// Fits on `view`; `warm` is the same fold's model from the previous round.
    fn fit<S: Sample>(
        &self,
        view: &TrainView<'_, S>,
        warm: Option<&Self::Model>,
        seed: u64,
    ) -> Result<Self::Model, FitError>;
    /// Writes one score per row of `rows` into `out`, in the same order.
    fn score(&self, model: &Self::Model, rows: &RowsView<'_>, out: &mut [f32]);
    /// Bytes of the training arrays `fit` builds for `rows` training rows of `nf` features
    /// (for the fit records); 0 if not counted.
    fn data_bytes(&self, rows: usize, nf: usize) -> u64 {
        let _ = (rows, nf);
        0
    }
}

/// Borrowed rows of features.
pub enum RowsView<'a> {
    /// Rows held as slices of features.
    Refs { rows: &'a [&'a [f32]] },
}

impl RowsView<'_> {
    /// The number of rows.
    pub fn len(&self) -> usize {
        match self {
            RowsView::Refs { rows } => rows.len(),
        }
    }

    /// True when there is no row.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The features of row `k` of the view.
    pub fn row(&self, k: usize) -> &[f32] {
        match self {
            RowsView::Refs { rows } => rows[k],
        }
    }
}

/// The training rows of one fit, borrowed from the member's sample: the rows outside fold
/// `fold`, decoys and the targets that are `selected` (every target without a selection).
pub struct TrainView<'a, S> {
    sample: &'a S,
    fold_of: &'a [usize],
    fold: usize,
    selected: Option<&'a [bool]>,
    pub feature_names: &'a [String],
}

impl<'a, S: Sample> TrainView<'a, S> {
    /// The rows of `sample` whose fold (`fold_of[i]` for row `i`) is not `fold`, without the
    /// targets that `selected` leaves out.
    pub fn new(
        sample: &'a S,
        fold_of: &'a [usize],
        fold: usize,
        selected: Option<&'a [bool]>,
        feature_names: &'a [String],
    ) -> Self {
        TrainView {
            sample,
            fold_of,
            fold,
            selected,
            feature_names,
        }
    }

    /// The number of features a row.
    pub fn nf(&self) -> usize {
        self.sample.nf()
    }

    /// Whether row `i` of the sample trains.
    fn keeps(&self, i: usize) -> bool {
        self.fold_of[i] != self.fold
            && (!self.sample.is_target(i) || self.selected.is_none_or(|s| s[i]))
    }

    /// Calls `f(row, label, group)` for each training row in row order; the label is true for
    /// a target.
    pub fn for_each(&self, mut f: impl FnMut(&[f32], bool, u32)) {
        for i in 0..self.sample.len() {
            if self.keeps(i) {
                f(
                    self.sample.row(i),
                    self.sample.is_target(i),
                    self.sample.group(i),
                );
            }
        }
    }

    /// The number of training rows and of positives among them.
    pub fn counts(&self) -> (usize, usize) {
        let (mut rows, mut positives) = (0, 0);
        for i in 0..self.sample.len() {
            if self.keeps(i) {
                rows += 1;
                positives += usize::from(self.sample.is_target(i));
            }
        }
        (rows, positives)
    }
}

/// Why a fit gave no model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FitError {
    SingleClass { pos: usize, n: usize },
    TooFewPositives { pos: usize, min: usize },
    ConstantScore,
    Learner(String),
}

impl fmt::Display for FitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            FitError::SingleClass { pos, n } => {
                write!(f, "training rows are single-class ({pos} targets of {n})")
            }
            FitError::TooFewPositives { pos, min } => write!(f, "{pos} positives < {min}"),
            FitError::ConstantScore => write!(f, "constant score"),
            FitError::Learner(s) => write!(f, "{s}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fit_error_texts_are_exact() {
        assert_eq!(
            FitError::SingleClass { pos: 0, n: 5 }.to_string(),
            "training rows are single-class (0 targets of 5)"
        );
        assert_eq!(
            FitError::TooFewPositives { pos: 3, min: 10 }.to_string(),
            "3 positives < 10"
        );
        assert_eq!(FitError::ConstantScore.to_string(), "constant score");
        assert_eq!(FitError::Learner("x".into()).to_string(), "x");
    }

    #[test]
    fn refs_view_returns_its_slices() {
        let (a, c) = ([0.0f32, 0.5], [2.0f32, 2.5]);
        let rows: Vec<&[f32]> = vec![&c[..], &a[..]];
        let v = RowsView::Refs { rows: &rows };
        assert_eq!(v.len(), 2);
        assert_eq!(v.row(0), &[2.0, 2.5]);
        assert_eq!(v.row(1), &[0.0, 0.5]);
    }
}
