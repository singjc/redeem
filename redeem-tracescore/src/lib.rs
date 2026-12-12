//! TraceScore is a pretrained scorer of candidate peak groups from extracted fragment and MS1 traces.
//!
//! This crate owns the trace signal reader, Candle model, training losses, and deployment
//! contract. The public ONNX contract is documented in the crate README.

pub mod checkpoint;
pub mod config;
pub mod data;
pub mod export;
mod legacy_model;
pub mod loss;
pub mod model;
pub mod train;
