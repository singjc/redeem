//! ONNX export of trained checkpoints for OpenDIA.

pub mod onnx;

pub use onnx::{build_graph, export};
