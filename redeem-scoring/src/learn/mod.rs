//! Shared modelling core for training learners: cross-validation, fold assignment, seeds, samples,
//! records, and the generic learner and training loop.

pub mod cv;
pub mod folds;
pub mod hash;
pub mod learner;
pub mod record;
pub mod sample;
pub mod seed;
pub mod train;
