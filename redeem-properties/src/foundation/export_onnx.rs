//! Opt-in ONNX graph boundary for the Foundation forward contract.
//!
//! This module deliberately stops at the stable tensor boundary. The current Candle model keeps
//! its featurizer, backbone, and heads private, while the local exporter requires an explicit
//! graph description rather than tracing Rust execution. Exporting the full forward model therefore
//! needs a follow-up adapter inside the model module. This boundary is still useful because it
//! constructs and tests the exact named input graph without changing training or inference.

use candle_onnx_export::{Dim, OnnxGraph, Shape, TensorElementType};

use super::{FoundationCheckpointMetadata, FoundationExportManifest};

/// Builds the named input boundary for the Foundation forward graph.
///
/// Outputs are intentionally not added. This is not a complete model export.
/// The missing graph body is blocked by private model internals and must be implemented beside
/// the model before checkpoint weights can be translated into ONNX initializers.
pub fn build_foundation_input_graph(metadata: &FoundationCheckpointMetadata) -> OnnxGraph {
    let manifest = FoundationExportManifest::for_model(&metadata.model);
    let mut graph = OnnxGraph::new("redeem_foundation_forward");
    let batch = Dim::from("batch");
    let sequence = Dim::from(manifest.sequence_length);

    graph.add_input(
        &manifest.input_names[0],
        TensorElementType::Int64,
        Shape::from_dims([batch.clone(), sequence.clone()]),
    );
    graph.add_input(
        &manifest.input_names[1],
        TensorElementType::Float32,
        Shape::from_dims([batch.clone(), sequence.clone(), Dim::from(2usize)]),
    );
    graph.add_input(
        &manifest.input_names[2],
        TensorElementType::Float32,
        Shape::from_dims([batch.clone(), Dim::from(8usize)]),
    );
    graph.add_input(
        &manifest.input_names[3],
        TensorElementType::Float32,
        Shape::from_dims([batch, sequence]),
    );
    graph
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::foundation::{FoundationModelConfig, FoundationTargetNormalizationConfig};

    fn metadata() -> FoundationCheckpointMetadata {
        FoundationCheckpointMetadata::new(
            FoundationModelConfig::default(),
            FoundationTargetNormalizationConfig::default(),
            vec!["unknown".to_string()],
        )
    }

    #[test]
    fn builds_named_foundation_input_boundary() {
        let graph = build_foundation_input_graph(&metadata());
        assert_eq!(graph.name(), "redeem_foundation_forward");
        assert_eq!(graph.inputs().len(), 4);
        assert_eq!(graph.inputs()[0].name, "aa_ids");
        assert_eq!(graph.inputs()[3].name, "residue_mask");
        assert!(graph.nodes().is_empty());
        assert!(graph.outputs().is_empty());
    }
}
