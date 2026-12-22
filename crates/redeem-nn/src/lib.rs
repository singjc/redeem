//! Model-agnostic Candle building blocks shared by every ReDeeM architecture:
//! layers, recurrent/transformer encoders, a checkpointable AdamW, learning-rate
//! schedules, device selection, and progress reporting. Nothing here knows about
//! peptides or a specific model.

pub mod bilstm;
pub mod device;
pub mod layers;
pub mod optim;
pub mod progress;
pub mod schedule;
pub mod sequential;
pub mod transformer;
