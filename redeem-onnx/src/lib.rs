//! Shared ONNX export primitives.
//!
//! This crate is the sole owner of the Candle ONNX exporter dependency. Re-exporting its public
//! graph types keeps downstream model crates independent of the git-only dependency declaration.

pub use candle_onnx_export::{
    ops, Attribute, Dim, Error, ExportOptions, Node, OnnxGraph, Result, Shape, TensorData,
    TensorElementType, Value,
};

pub mod graph;
pub use graph::*;
pub mod tensor_table;
pub use tensor_table::TensorTable;
