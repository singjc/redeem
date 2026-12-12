//! TraceScore is a pretrained scorer of candidate peak groups from extracted fragment and MS1 traces.
//!
//! This crate owns the trace signal reader, Candle model, training losses, and deployment
//! contract. The public ONNX contract is documented in the crate README.

pub mod building_blocks;
pub mod checkpoint;
pub mod config;
pub mod data;
pub mod export;
pub mod loss;
pub mod model;
mod model_impl;
pub mod train;
