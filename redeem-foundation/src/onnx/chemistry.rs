//! Opt-in ONNX export hooks for the version-neutral Foundation forward contract.
//!
//! The graph is assembled explicitly rather than tracing Candle execution. The hook keeps the
//! public model API unchanged while making the deployable tensor contract and checkpoint tensor
//! names inspectable in tests and downstream exporters.

use crate::{FoundationCheckpointMetadata, FoundationExportContext, FoundationExportInitializers};
use redeem_onnx::graph::*;
use candle_core::{DType, Device, Tensor};
use redeem_onnx::{
    ops, Attribute, Dim, Node, OnnxGraph, Shape, TensorData, TensorElementType, Value,
};
use std::collections::HashMap;
use std::path::Path;

use crate::config::FoundationMs2OutputActivation;
use crate::FoundationExportManifest;

use super::*;
use super::{composed::*, context::*, forward::*, heads::*, lowering::*, pair::*, tensor_table::*, transformer::*};

pub fn build_foundation_atom_input_gemm_graph(
    metadata: &FoundationCheckpointMetadata,
    tensors: &FoundationTensorTable,
) -> redeem_onnx::Result<OnnxGraph> {
    let features = metadata.model.peptide.atom_feature_dim;
    let hidden = metadata.model.peptide.graph_hidden_dim;
    let weight = tensors
        .initializer("chemistry.atom_input.weight", "chemistry.atom_input.weight")
        .map_err(|error| redeem_onnx::Error::InvalidGraph(error.to_string()))?;
    let bias = tensors
        .initializer("chemistry.atom_input.bias", "chemistry.atom_input.bias")
        .map_err(|error| redeem_onnx::Error::InvalidGraph(error.to_string()))?;
    if weight.dims != vec![hidden as i64, features as i64] {
        return Err(redeem_onnx::Error::InvalidGraph(format!(
            "atom input weight has shape {:?}, expected [{hidden}, {features}]",
            weight.dims
        )));
    }
    if bias.dims != vec![hidden as i64] {
        return Err(redeem_onnx::Error::InvalidGraph(format!(
            "atom input bias has shape {:?}, expected [{hidden}]",
            bias.dims
        )));
    }

    let mut graph = OnnxGraph::new("redeem_foundation_atom_input_gemm");
    let atoms = graph.add_input(
        "atom_features_flat",
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch_atoms"), Dim::from(features)]),
    );
    graph.add_initializer(weight);
    graph.add_initializer(bias);
    let output = ops::linear(
        &mut graph,
        atoms,
        "chemistry.atom_input.weight",
        Some("chemistry.atom_input.bias"),
        "atom_hidden",
    )?;
    graph.add_output(Value::new(
        output.name,
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch_atoms"), Dim::from(hidden)]),
    ));
    Ok(graph)
}

/// Build the next executable operation in the production pair encoder.
///
/// `pair_encoder::encode_residues` applies the flattened `[B*L,A,H]` atom mask after
/// `chemistry.atom_input`. This slice restores the public four-dimensional atom-hidden
/// boundary and uses ONNX broadcasting for `hidden * atom_mask[..., None]`.
pub fn build_foundation_atom_mask_graph(
    metadata: &FoundationCheckpointMetadata,
) -> redeem_onnx::Result<OnnxGraph> {
    let atom_count = metadata.model.peptide.max_atoms_per_residue;
    let hidden = metadata.model.peptide.graph_hidden_dim;
    let mut graph = OnnxGraph::new("redeem_foundation_atom_mask");
    let atom_hidden = graph.add_input(
        "atom_hidden",
        TensorElementType::Float32,
        Shape::from_dims([
            Dim::from("batch"),
            Dim::from("sequence"),
            Dim::from(atom_count),
            Dim::from(hidden),
        ]),
    );
    let atom_mask = graph.add_input(
        "atom_mask",
        TensorElementType::Float32,
        Shape::from_dims([
            Dim::from("batch"),
            Dim::from("sequence"),
            Dim::from(atom_count),
        ]),
    );
    let expanded_mask = ops::unsqueeze_axes(&mut graph, atom_mask, &[3], "atom_mask_expanded")?;
    let output = ops::mul(&mut graph, atom_hidden, expanded_mask, "masked_atom_hidden")?;
    graph.add_output(Value::new(
        output.name,
        TensorElementType::Float32,
        Shape::from_dims([
            Dim::from("batch"),
            Dim::from("sequence"),
            Dim::from(atom_count),
            Dim::from(hidden),
        ]),
    ));
    Ok(graph)
}

pub(crate) fn build_foundation_flat_atom_mask_graph(
    metadata: &FoundationCheckpointMetadata,
) -> redeem_onnx::Result<OnnxGraph> {
    let atom_count = metadata.model.peptide.max_atoms_per_residue;
    let hidden = metadata.model.peptide.graph_hidden_dim;
    let mut graph = OnnxGraph::new("redeem_foundation_flat_atom_mask");
    let atom_hidden = graph.add_input(
        "atom_hidden",
        TensorElementType::Float32,
        Shape::from_dims([
            Dim::from("batch_atoms"),
            Dim::from(atom_count),
            Dim::from(hidden),
        ]),
    );
    let atom_mask = graph.add_input(
        "atom_mask",
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch_atoms"), Dim::from(atom_count)]),
    );
    let expanded_mask = ops::unsqueeze_axes(&mut graph, atom_mask, &[2], "atom_mask_expanded")?;
    let output = ops::mul(&mut graph, atom_hidden, expanded_mask, "masked_atom_hidden")?;
    graph.add_output(Value::new(
        output.name,
        TensorElementType::Float32,
        Shape::from_dims([
            Dim::from("batch_atoms"),
            Dim::from(atom_count),
            Dim::from(hidden),
        ]),
    ));
    Ok(graph)
}

/// Build the flattened atom-mask variant used by the internal graph-message bridge.
///
/// The public helper above retains the four-dimensional contract. The encoder bridge reaches
/// graph-message layers after flattening residue rows, so it uses this private rank-3 variant.
/// flattened `[batch_items, hidden]` states and an equally shaped mask. It emits
/// `mask * (input + input @ weight.T + bias)` using real ONNX nodes and the exact checkpoint
/// namespace supplied by the caller. Keeping the flattened boundary avoids inventing dynamic
/// reshape metadata while still making the residual and masking semantics testable.
pub fn build_foundation_masked_linear_residual_graph(
    metadata: &FoundationCheckpointMetadata,
    tensors: &FoundationTensorTable,
    weight_name: &str,
    bias_name: &str,
) -> redeem_onnx::Result<OnnxGraph> {
    let hidden = metadata.model.peptide.graph_hidden_dim;
    let weight = tensors
        .initializer(weight_name, "layer.weight")
        .map_err(|error| redeem_onnx::Error::InvalidGraph(error.to_string()))?;
    let bias = tensors
        .initializer(bias_name, "layer.bias")
        .map_err(|error| redeem_onnx::Error::InvalidGraph(error.to_string()))?;
    if weight.dims != vec![hidden as i64, hidden as i64] {
        return Err(redeem_onnx::Error::InvalidGraph(format!(
            "masked residual weight has shape {:?}, expected [{hidden}, {hidden}]",
            weight.dims
        )));
    }
    if bias.dims != vec![hidden as i64] {
        return Err(redeem_onnx::Error::InvalidGraph(format!(
            "masked residual bias has shape {:?}, expected [{hidden}]",
            bias.dims
        )));
    }

    let mut graph = OnnxGraph::new("redeem_foundation_masked_linear_residual");
    let state = graph.add_input(
        "state",
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch_items"), Dim::from(hidden)]),
    );
    let mask = graph.add_input(
        "mask",
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch_items"), Dim::from(hidden)]),
    );
    graph.add_initializer(weight);
    graph.add_initializer(bias);
    let projected = ops::linear(
        &mut graph,
        state.clone(),
        "layer.weight",
        Some("layer.bias"),
        "projected",
    )?;
    let residual = ops::add(&mut graph, state, projected, "residual")?;
    let output = ops::mul(&mut graph, residual, mask, "masked_residual")?;
    graph.add_output(Value::new(
        output.name,
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch_items"), Dim::from(hidden)]),
    ));
    Ok(graph)
}

/// Build one native `GraphMessageLayer` export slice from the production pair encoder.
///
/// The boundary is the layer's actual flattened graph contract:
/// `hidden [B*L,A,H]`, dense `adjacency [B*L,A,A]`, and `atom_mask [B*L,A]`.
/// The emitted graph performs degree-normalized adjacency aggregation, learned self and
/// neighbor projections, ReLU, learned output projection, residual LayerNorm, and atom masking.
pub fn build_foundation_graph_message_graph(
    metadata: &FoundationCheckpointMetadata,
    tensors: &FoundationTensorTable,
    layer: usize,
) -> redeem_onnx::Result<OnnxGraph> {
    let atoms = metadata.model.peptide.max_atoms_per_residue;
    let hidden = metadata.model.peptide.graph_hidden_dim;
    let prefix = format!("chemistry.graph.{layer}");
    let names = [
        ("self.weight", format!("{prefix}.self.weight")),
        ("self.bias", format!("{prefix}.self.bias")),
        ("neighbor.weight", format!("{prefix}.neighbor.weight")),
        ("neighbor.bias", format!("{prefix}.neighbor.bias")),
        ("output.weight", format!("{prefix}.output.weight")),
        ("output.bias", format!("{prefix}.output.bias")),
        ("norm.weight", format!("{prefix}.norm.weight")),
        ("norm.bias", format!("{prefix}.norm.bias")),
    ];
    for (short, checkpoint_name) in &names {
        let expected = if short == &"norm.weight" {
            vec![hidden as i64]
        } else if short.ends_with("weight") {
            vec![hidden as i64, hidden as i64]
        } else {
            vec![hidden as i64]
        };
        let initializer = tensors
            .initializer(checkpoint_name, &format!("graph.{layer}.{short}"))
            .map_err(|error| redeem_onnx::Error::InvalidGraph(error.to_string()))?;
        if initializer.dims != expected {
            return Err(redeem_onnx::Error::InvalidGraph(format!(
                "graph layer tensor `{checkpoint_name}` has shape {:?}, expected {:?}",
                initializer.dims, expected
            )));
        }
    }

    let mut graph = OnnxGraph::new(format!("redeem_foundation_graph_message_{layer}"));
    let hidden_input = graph.add_input(
        "atom_hidden",
        TensorElementType::Float32,
        Shape::from_dims([
            Dim::from("batch_atoms"),
            Dim::from(atoms),
            Dim::from(hidden),
        ]),
    );
    let adjacency = graph.add_input(
        "adjacency",
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch_atoms"), Dim::from(atoms), Dim::from(atoms)]),
    );
    let atom_mask = graph.add_input(
        "atom_mask",
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch_atoms"), Dim::from(atoms)]),
    );

    for (short, checkpoint_name) in &names {
        let initializer = tensors
            .initializer(checkpoint_name, &format!("graph.{layer}.{short}"))
            .map_err(|error| redeem_onnx::Error::InvalidGraph(error.to_string()))?;
        graph.add_initializer(initializer);
    }

    let degrees = ops::reduce_sum_axes(&mut graph, adjacency.clone(), &[2], true, "degrees")?;
    let epsilon = TensorData::from_f32("degree_epsilon", &[], &[1e-6])
        .map_err(|error| redeem_onnx::Error::InvalidGraph(error.to_string()))?;
    graph.add_initializer(epsilon);
    let epsilon = Value::new(
        "degree_epsilon",
        TensorElementType::Float32,
        Shape::from_dims(Vec::<Dim>::new()),
    );
    let safe_degrees = Value::new(
        "safe_degrees",
        TensorElementType::Float32,
        Shape::from_dims([
            Dim::from("batch_atoms"),
            Dim::from(atoms),
            Dim::from(1usize),
        ]),
    );
    let max_degree_name = graph.unique_name("max_degree");
    graph.add_node(Node::new(
        max_degree_name,
        "Max",
        vec![degrees.name, epsilon.name],
        vec![safe_degrees.name.clone()],
    ));
    let normalized = ops::div(&mut graph, adjacency, safe_degrees, "normalized_adjacency")?;
    let neighbor_state = ops::matmul(
        &mut graph,
        normalized,
        hidden_input.clone(),
        "neighbor_state",
    )?;
    let neighbor_flat = ops::reshape_to(
        &mut graph,
        neighbor_state,
        &[-1, hidden as i64],
        "neighbor_flat",
    )?;
    let neighbor_projection_flat = ops::linear(
        &mut graph,
        neighbor_flat,
        &format!("graph.{layer}.neighbor.weight"),
        Some(&format!("graph.{layer}.neighbor.bias")),
        "neighbor_projection_flat",
    )?;
    let neighbor_projection = ops::reshape_to(
        &mut graph,
        neighbor_projection_flat,
        &[-1, atoms as i64, hidden as i64],
        "neighbor_projection",
    )?;
    let self_flat = ops::reshape_to(
        &mut graph,
        hidden_input.clone(),
        &[-1, hidden as i64],
        "self_flat",
    )?;
    let self_projection_flat = ops::linear(
        &mut graph,
        self_flat,
        &format!("graph.{layer}.self.weight"),
        Some(&format!("graph.{layer}.self.bias")),
        "self_projection_flat",
    )?;
    let self_projection = ops::reshape_to(
        &mut graph,
        self_projection_flat,
        &[-1, atoms as i64, hidden as i64],
        "self_projection",
    )?;
    let pre_activation = ops::add(
        &mut graph,
        self_projection,
        neighbor_projection,
        "pre_activation",
    )?;
    let update = ops::relu(&mut graph, pre_activation, "update")?;
    let update_flat = ops::reshape_to(&mut graph, update, &[-1, hidden as i64], "update_flat")?;
    let update_projection_flat = ops::linear(
        &mut graph,
        update_flat,
        &format!("graph.{layer}.output.weight"),
        Some(&format!("graph.{layer}.output.bias")),
        "output_projection_flat",
    )?;
    let update_projection = ops::reshape_to(
        &mut graph,
        update_projection_flat,
        &[-1, atoms as i64, hidden as i64],
        "output_projection",
    )?;
    let residual = ops::add(&mut graph, hidden_input, update_projection, "residual")?;
    let normalized = ops::layer_normalization(
        &mut graph,
        residual,
        format!("graph.{layer}.norm.weight"),
        Some(format!("graph.{layer}.norm.bias")),
        -1,
        1e-5,
        "normalized_hidden",
    )?;
    let expanded_mask = ops::unsqueeze_axes(&mut graph, atom_mask, &[2], "atom_mask_expanded")?;
    let output = ops::mul(&mut graph, normalized, expanded_mask, "masked_atom_hidden")?;
    graph.add_output(Value::new(
        output.name,
        TensorElementType::Float32,
        Shape::from_dims([
            Dim::from("batch_atoms"),
            Dim::from(atoms),
            Dim::from(hidden),
        ]),
    ));
    Ok(graph)
}

/// Build the native residue pooling slice used by `ProductionPairEncoder::encode_residues`.
///
/// The slice keeps the flattened `[batch_residues, atoms, graph_hidden]` boundary used after
/// graph message passing. It performs masked mean pooling with the same minimum denominator as
/// Candle, then adds the checkpoint-backed `chemistry.graph_to_residue` and
/// `chemistry.raw_to_residue` projections. The public 13-input forward graph remains unchanged.
pub fn build_foundation_graph_to_residue_pooling_graph(
    metadata: &FoundationCheckpointMetadata,
    tensors: &FoundationTensorTable,
) -> redeem_onnx::Result<OnnxGraph> {
    let atoms = metadata.model.peptide.max_atoms_per_residue;
    let graph_hidden = metadata.model.peptide.graph_hidden_dim;
    let features = metadata.model.peptide.atom_feature_dim;
    let model_dim = metadata.model.peptide.model_dim;
    let graph_weight = tensors
        .initializer(
            "chemistry.graph_to_residue.weight",
            "chemistry.graph_to_residue.weight",
        )
        .map_err(|error| redeem_onnx::Error::InvalidGraph(error.to_string()))?;
    let graph_bias = tensors
        .initializer(
            "chemistry.graph_to_residue.bias",
            "chemistry.graph_to_residue.bias",
        )
        .map_err(|error| redeem_onnx::Error::InvalidGraph(error.to_string()))?;
    let raw_weight = tensors
        .initializer(
            "chemistry.raw_to_residue.weight",
            "chemistry.raw_to_residue.weight",
        )
        .map_err(|error| redeem_onnx::Error::InvalidGraph(error.to_string()))?;
    let raw_bias = tensors
        .initializer(
            "chemistry.raw_to_residue.bias",
            "chemistry.raw_to_residue.bias",
        )
        .map_err(|error| redeem_onnx::Error::InvalidGraph(error.to_string()))?;
    for (name, initializer, expected) in [
        (
            "chemistry.graph_to_residue.weight",
            &graph_weight,
            vec![model_dim as i64, graph_hidden as i64],
        ),
        (
            "chemistry.graph_to_residue.bias",
            &graph_bias,
            vec![model_dim as i64],
        ),
        (
            "chemistry.raw_to_residue.weight",
            &raw_weight,
            vec![model_dim as i64, features as i64],
        ),
        (
            "chemistry.raw_to_residue.bias",
            &raw_bias,
            vec![model_dim as i64],
        ),
    ] {
        if initializer.dims != expected {
            return Err(redeem_onnx::Error::InvalidGraph(format!(
                "pooling tensor `{name}` has shape {:?}, expected {:?}",
                initializer.dims, expected
            )));
        }
    }

    let mut graph = OnnxGraph::new("redeem_foundation_graph_to_residue_pooling");
    let atom_hidden = graph.add_input(
        "atom_hidden",
        TensorElementType::Float32,
        Shape::from_dims([
            Dim::from("batch_residues"),
            Dim::from(atoms),
            Dim::from(graph_hidden),
        ]),
    );
    let atom_mask = graph.add_input(
        "atom_mask",
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch_residues"), Dim::from(atoms)]),
    );
    let raw_chemistry = graph.add_input(
        "raw_chemistry",
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch_residues"), Dim::from(features)]),
    );
    graph.add_initializer(graph_weight);
    graph.add_initializer(graph_bias);
    graph.add_initializer(raw_weight);
    graph.add_initializer(raw_bias);

    let expanded_mask =
        ops::unsqueeze_axes(&mut graph, atom_mask.clone(), &[2], "atom_mask_expanded")?;
    let masked = ops::mul(&mut graph, atom_hidden, expanded_mask, "masked_atom_hidden")?;
    let sum = ops::reduce_sum_axes(&mut graph, masked, &[1], false, "atom_sum")?;
    let denominator = ops::reduce_sum_axes(&mut graph, atom_mask, &[1], true, "atom_count")?;
    let epsilon = TensorData::from_f32("pool_epsilon", &[], &[1.0])
        .map_err(|error| redeem_onnx::Error::InvalidGraph(error.to_string()))?;
    graph.add_initializer(epsilon);
    let epsilon = Value::new(
        "pool_epsilon",
        TensorElementType::Float32,
        Shape::from_dims(Vec::<Dim>::new()),
    );
    let safe_denominator = Value::new(
        "safe_atom_count",
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch_residues"), Dim::from(1usize)]),
    );
    let clamp_node = graph.unique_name("pool_clamp");
    graph.add_node(Node::new(
        clamp_node,
        "Max",
        vec![denominator.name, epsilon.name],
        vec![safe_denominator.name.clone()],
    ));
    let mean = ops::div(&mut graph, sum, safe_denominator, "graph_mean")?;
    let graph_projection = ops::linear(
        &mut graph,
        mean,
        "chemistry.graph_to_residue.weight",
        Some("chemistry.graph_to_residue.bias"),
        "graph_residue",
    )?;
    let raw_projection = ops::linear(
        &mut graph,
        raw_chemistry,
        "chemistry.raw_to_residue.weight",
        Some("chemistry.raw_to_residue.bias"),
        "raw_residue",
    )?;
    let output = ops::add(
        &mut graph,
        graph_projection,
        raw_projection,
        "residue_hidden",
    )?;
    graph.add_output(Value::new(
        output.name,
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch_residues"), Dim::from(model_dim)]),
    ));
    Ok(graph)
}

/// Build the residue embedding boundary used by the pair-aware encoder.
///
/// Inputs are the pooled chemistry representation `[B,L,D]`, residue ids `[B,L]`, and
/// residue mask `[B,L]`. Position ids are intentionally fixed to `0..L` because the
/// production encoder creates them internally. The slice ends after `sequence.input_norm`
/// and masking, before task tokens, pair blocks, and specialist heads. Those later components
/// are not exported here, so this function must not be read as full model parity.
pub fn build_foundation_residue_embedding_graph(
    metadata: &FoundationCheckpointMetadata,
    tensors: &FoundationTensorTable,
) -> redeem_onnx::Result<OnnxGraph> {
    let sequence = metadata.model.peptide.max_sequence_len;
    let model_dim = metadata.model.peptide.model_dim;
    let residue_weight = tensors
        .initializer(
            "sequence.residue_embedding.weight",
            "sequence.residue_embedding.weight",
        )
        .map_err(|error| redeem_onnx::Error::InvalidGraph(error.to_string()))?;
    let position_weight = tensors
        .initializer(
            "sequence.position_embedding.weight",
            "sequence.position_embedding.weight",
        )
        .map_err(|error| redeem_onnx::Error::InvalidGraph(error.to_string()))?;
    let norm_weight = tensors
        .initializer("sequence.input_norm.weight", "sequence.input_norm.weight")
        .map_err(|error| redeem_onnx::Error::InvalidGraph(error.to_string()))?;
    let norm_bias = tensors
        .initializer("sequence.input_norm.bias", "sequence.input_norm.bias")
        .map_err(|error| redeem_onnx::Error::InvalidGraph(error.to_string()))?;
    for (name, initializer, expected) in [
        (
            "sequence.residue_embedding.weight",
            &residue_weight,
            vec![21, model_dim as i64],
        ),
        (
            "sequence.position_embedding.weight",
            &position_weight,
            vec![sequence as i64, model_dim as i64],
        ),
        (
            "sequence.input_norm.weight",
            &norm_weight,
            vec![model_dim as i64],
        ),
        (
            "sequence.input_norm.bias",
            &norm_bias,
            vec![model_dim as i64],
        ),
    ] {
        if initializer.dims != expected {
            return Err(redeem_onnx::Error::InvalidGraph(format!(
                "residue embedding tensor `{name}` has shape {:?}, expected {:?}",
                initializer.dims, expected
            )));
        }
    }

    let mut graph = OnnxGraph::new("redeem_foundation_residue_embedding");
    let chemistry = graph.add_input(
        "residue_chemistry",
        TensorElementType::Float32,
        Shape::from_dims([
            Dim::from("batch"),
            Dim::from("sequence"),
            Dim::from(model_dim),
        ]),
    );
    let residue_ids = graph.add_input(
        "residue_ids",
        TensorElementType::Uint32,
        Shape::from_dims([Dim::from("batch"), Dim::from("sequence")]),
    );
    let residue_mask = graph.add_input(
        "residue_mask",
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch"), Dim::from("sequence")]),
    );
    graph.add_initializer(residue_weight);
    graph.add_initializer(position_weight);
    graph.add_initializer(norm_weight);
    graph.add_initializer(norm_bias);
    // ONNX Gather accepts INT32/INT64 indices, while the native Foundation input contract uses
    // UINT32 residue ids. Keep the public input dtype unchanged and cast only at the graph edge.
    let residue_indices = ops::cast(
        &mut graph,
        residue_ids.clone(),
        TensorElementType::Int64,
        "residue_indices_i64",
    )?;
    let sequence_embedding = ops::gather(
        &mut graph,
        "sequence.residue_embedding.weight",
        residue_indices,
        0,
        "sequence_embedding",
    )?;
    let position_ids = TensorData::from_i64(
        "position_ids",
        &[sequence as i64],
        &(0..sequence as i64).collect::<Vec<_>>(),
    )
    .map_err(|error| redeem_onnx::Error::InvalidGraph(error.to_string()))?;
    let position_ids = ops::constant(&mut graph, position_ids, "position_ids")?;
    let position_embedding = ops::gather(
        &mut graph,
        "sequence.position_embedding.weight",
        position_ids,
        0,
        "position_embedding",
    )?;
    graph.add_initializer(
        TensorData::from_i64("position_embedding.length_index", &[], &[1])
            .map_err(|e| redeem_onnx::Error::InvalidGraph(e.to_string()))?,
    );
    graph.add_initializer(
        TensorData::from_i64("position_embedding.unsqueeze_axes", &[1], &[0])
            .map_err(|e| redeem_onnx::Error::InvalidGraph(e.to_string()))?,
    );
    graph.add_initializer(
        TensorData::from_i64("position_embedding.slice_start", &[1], &[0])
            .map_err(|e| redeem_onnx::Error::InvalidGraph(e.to_string()))?,
    );
    graph.add_initializer(
        TensorData::from_i64("position_embedding.slice_axis", &[1], &[0])
            .map_err(|e| redeem_onnx::Error::InvalidGraph(e.to_string()))?,
    );
    graph.add_initializer(
        TensorData::from_i64("position_embedding.slice_step", &[1], &[1])
            .map_err(|e| redeem_onnx::Error::InvalidGraph(e.to_string()))?,
    );
    add_raw_node(
        &mut graph,
        "Shape",
        "position_embedding.residue_shape",
        vec![residue_ids.name.clone()],
        vec![],
    );
    add_raw_node(
        &mut graph,
        "Gather",
        "position_embedding.length",
        vec![
            "position_embedding.residue_shape".into(),
            "position_embedding.length_index".into(),
        ],
        vec![Attribute::int("axis", 0)],
    );
    add_raw_node(
        &mut graph,
        "Unsqueeze",
        "position_embedding.length_vec",
        vec![
            "position_embedding.length".into(),
            "position_embedding.unsqueeze_axes".into(),
        ],
        vec![],
    );
    add_raw_node(
        &mut graph,
        "Slice",
        "position_embedding_runtime",
        vec![
            position_embedding.name,
            "position_embedding.slice_start".into(),
            "position_embedding.length_vec".into(),
            "position_embedding.slice_axis".into(),
            "position_embedding.slice_step".into(),
        ],
        vec![],
    );
    let position_embedding = Value::new(
        "position_embedding_runtime",
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("sequence"), Dim::from(model_dim)]),
    );
    let summed = ops::add(&mut graph, chemistry, sequence_embedding, "residue_input")?;
    let summed = ops::add(
        &mut graph,
        summed,
        position_embedding,
        "residue_input_with_position",
    )?;
    let normalized = ops::layer_normalization(
        &mut graph,
        summed,
        "sequence.input_norm.weight",
        Some("sequence.input_norm.bias"),
        -1,
        1e-5,
        "normalized_residues",
    )?;
    let mask = ops::unsqueeze_axes(&mut graph, residue_mask, &[2], "residue_mask_expanded")?;
    let output = ops::mul(&mut graph, normalized, mask, "residue_embeddings")?;
    graph.add_output(Value::new(
        output.name,
        TensorElementType::Float32,
        Shape::from_dims([
            Dim::from("batch"),
            Dim::from("sequence"),
            Dim::from(model_dim),
        ]),
    ));
    Ok(graph)
}

