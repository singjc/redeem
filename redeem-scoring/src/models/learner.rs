//! Minimal object-safe learner seam for alternative semi-supervised scorers.

/// A fitted scorer consumes one feature row and returns a higher-is-better score.
pub trait Scorer: Send + Sync {
    fn score(&self, row: &[f64]) -> f64;
    fn weights(&self) -> Option<&[f64]> { None }
}

/// A learner fits a scorer from target/decoy-labelled rows.
pub trait Learner: Send + Sync {
    fn fit(&self, rows: &[Vec<f64>], labels: &[bool]) -> Result<Box<dyn Scorer>, String>;
}
