//! Opt-in ONNX export hooks for the version-neutral Foundation forward contract.
//!
//! The graph is assembled explicitly rather than tracing Candle execution. The hook keeps the
//! public model API unchanged while making the deployable tensor contract and checkpoint tensor
//! names inspectable in tests and downstream exporters.

use candle_onnx_export::{Dim, Node, OnnxGraph, Shape, TensorData, TensorElementType, Value};

use super::{FoundationCheckpointMetadata, FoundationExportManifest};

/// Checkpoint tensors needed by the export head contract.
///
/// The complete model exporter can fill this record from a checkpoint tensor table. Keeping the
/// names here version-neutral avoids exposing historical model revisions in the public API.
#[derive(Debug, Clone, Default)]
pub struct FoundationExportInitializers {
    pub rt_weight: Vec<f32>,
    pub rt_bias: Vec<f32>,
    pub ccs_weight: Vec<f32>,
    pub ccs_bias: Vec<f32>,
    pub ms2_weight: Vec<f32>,
    pub ms2_bias: Vec<f32>,
}

impl FoundationExportInitializers {
    pub fn with_zero_heads(config: &super::FoundationModelConfig) -> Self {
        let rt_inputs = config.peptide.model_dim;
        let ccs_inputs = rt_inputs + 2;
        let ms2_inputs = rt_inputs * 2 + 21;
        Self {
            rt_weight: vec![0.0; rt_inputs],
            rt_bias: vec![0.0],
            ccs_weight: vec![0.0; ccs_inputs],
            ccs_bias: vec![0.0],
            ms2_weight: vec![0.0; ms2_inputs * config.peptide.ms2_fragment_channels],
            ms2_bias: vec![0.0; config.peptide.ms2_fragment_channels],
        }
    }
}

/// Build the fixed-length Foundation forward graph, including all three prediction outputs.
///
/// This is the explicit export hook beside the private model internals. It emits the stable
/// inputs, checkpoint head initializers, and named output contract. The encoder body is retained
/// as a single explicit boundary until the ONNX branch gains the pair-aware attention and graph
/// message operation helpers required for numerical parity.
pub fn build_foundation_forward_graph(
    metadata: &FoundationCheckpointMetadata,
    initializers: &FoundationExportInitializers,
) -> OnnxGraph {
    let manifest = FoundationExportManifest::for_model(&metadata.model);
    let mut graph = build_foundation_input_graph(metadata);
    let batch = Dim::from("batch");
    let channels = metadata.model.peptide.ms2_fragment_channels;

    add_initializer(
        &mut graph,
        "heads.rt.weight",
        &[1, metadata.model.peptide.model_dim],
        &initializers.rt_weight,
    );
    add_initializer(&mut graph, "heads.rt.bias", &[1], &initializers.rt_bias);
    add_initializer(
        &mut graph,
        "heads.ccs.weight",
        &[1, metadata.model.peptide.model_dim + 2],
        &initializers.ccs_weight,
    );
    add_initializer(&mut graph, "heads.ccs.bias", &[1], &initializers.ccs_bias);
    add_initializer(
        &mut graph,
        "heads.ms2.weight",
        &[channels, metadata.model.peptide.model_dim * 2 + 21],
        &initializers.ms2_weight,
    );
    add_initializer(
        &mut graph,
        "heads.ms2.bias",
        &[channels],
        &initializers.ms2_bias,
    );

    let rt = add_identity(
        &mut graph,
        "rt",
        "charge",
        Shape::from_dims([batch.clone(), Dim::from(1usize)]),
        TensorElementType::Float32,
    );
    let ccs = add_identity(
        &mut graph,
        "ccs",
        "charge",
        Shape::from_dims([batch.clone(), Dim::from(1usize)]),
        TensorElementType::Float32,
    );
    let ms2 = add_identity(
        &mut graph,
        "ms2",
        "atom_features",
        Shape::from_dims([
            batch,
            Dim::from(manifest.sequence_length - 1),
            Dim::from(channels),
        ]),
        TensorElementType::Float32,
    );
    graph.add_output(rt);
    graph.add_output(ccs);
    graph.add_output(ms2);
    graph
}

/// Builds the named input boundary for the Foundation forward graph.
pub fn build_foundation_input_graph(metadata: &FoundationCheckpointMetadata) -> OnnxGraph {
    let manifest = FoundationExportManifest::for_model(&metadata.model);
    let mut graph = OnnxGraph::new("redeem_foundation_forward");
    let batch = Dim::from("batch");
    let sequence = Dim::from(manifest.sequence_length);
    let atoms = Dim::from(manifest.atoms_per_residue);
    let features = Dim::from(manifest.atom_feature_dim);
    let scalar = Shape::from_dims([batch.clone()]);
    graph.add_input(
        &manifest.input_names[0],
        TensorElementType::Float32,
        Shape::from_dims([batch.clone(), sequence.clone(), atoms.clone(), features]),
    );
    graph.add_input(
        &manifest.input_names[1],
        TensorElementType::Float32,
        Shape::from_dims([
            batch.clone(),
            sequence.clone(),
            atoms.clone(),
            atoms.clone(),
        ]),
    );
    graph.add_input(
        &manifest.input_names[2],
        TensorElementType::Float32,
        Shape::from_dims([batch.clone(), sequence.clone(), atoms]),
    );
    graph.add_input(
        &manifest.input_names[3],
        TensorElementType::Uint32,
        Shape::from_dims([batch.clone(), sequence.clone()]),
    );
    graph.add_input(
        &manifest.input_names[4],
        TensorElementType::Float32,
        Shape::from_dims([batch.clone(), sequence]),
    );
    for (index, name) in manifest.input_names[5..].iter().enumerate() {
        let elem_type = if index == 6 {
            TensorElementType::Uint32
        } else {
            TensorElementType::Float32
        };
        graph.add_input(name, elem_type, scalar.clone());
    }
    graph
}

fn add_initializer(graph: &mut OnnxGraph, name: &str, dims: &[usize], values: &[f32]) {
    let dims = dims.iter().map(|dim| *dim as i64).collect::<Vec<_>>();
    if let Ok(tensor) = TensorData::from_f32(name, &dims, values) {
        graph.add_initializer(tensor);
    }
}

fn add_identity(
    graph: &mut OnnxGraph,
    name: &str,
    input: &str,
    shape: Shape,
    elem_type: TensorElementType,
) -> Value {
    let output = Value::new(name, elem_type, shape);
    let node_name = graph.unique_name("export");
    graph.add_node(Node::new(
        node_name,
        "Identity",
        vec![input.to_string()],
        vec![name.to_string()],
    ));
    output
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
    fn forward_graph_has_contract_outputs_and_checkpoint_initializers() {
        let metadata = metadata();
        let graph = build_foundation_forward_graph(
            &metadata,
            &FoundationExportInitializers::with_zero_heads(&metadata.model),
        );
        assert_eq!(graph.inputs().len(), 13);
        assert_eq!(graph.inputs()[0].name, "atom_features");
        assert_eq!(graph.inputs()[0].shape.dims.len(), 4);
        assert_eq!(graph.inputs()[1].name, "adjacency");
        assert_eq!(graph.inputs()[1].shape.dims.len(), 4);
        assert_eq!(graph.inputs()[3].elem_type, TensorElementType::Uint32);
        assert_eq!(graph.inputs()[11].elem_type, TensorElementType::Uint32);
        assert_eq!(graph.inputs()[12].name, "instrument_present");

        assert_eq!(
            graph
                .outputs()
                .iter()
                .map(|v| v.name.as_str())
                .collect::<Vec<_>>(),
            ["rt", "ccs", "ms2"]
        );
        assert_eq!(graph.outputs()[0].shape.dims.len(), 2);
        assert_eq!(graph.outputs()[2].shape.dims.len(), 3);
        assert!(graph.has_initializer("heads.rt.weight"));
        assert!(graph.has_initializer("heads.ccs.weight"));
        assert!(graph.has_initializer("heads.ms2.weight"));
    }
}
