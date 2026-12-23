//! Model-agnostic Candle building blocks shared by every ReDeeM architecture:
//! layers, recurrent/transformer encoders, a checkpointable AdamW, learning-rate
//! schedules, device selection, progress reporting, and a generic [`trainer::Trainable`]
//! training loop. Nothing here knows about peptides or a specific model.
//!
//! Architectures integrate by implementing [`trainer::Trainable`] with a batch type
//! owned by their crate. Peptdeep can use one loss implementation for RT, CCS, MS2,
//! and future diffusion/classifier models. A diffusion or classifier model can do
//! the same when its objective is one scalar loss per batch. Foundation's
//! multi-task objective may need a small adapter that combines task losses before
//! calling the trainer, or it may retain a task-aware loop when per-task metrics
//! and schedules are part of its public behavior.

pub mod bilstm;
pub mod device;
pub mod layers;
pub mod optim;
pub mod progress;
pub mod schedule;
pub mod sequential;
pub mod summary;
pub mod trainer;
pub mod transformer;
