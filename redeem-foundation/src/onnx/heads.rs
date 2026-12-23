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
use super::{chemistry::*, composed::*, context::*, forward::*, lowering::*, pair::*, tensor_table::*, transformer::*};

pub fn build_foundation_output_normalization_graph(
    metadata: &FoundationCheckpointMetadata,
    tensors: &FoundationTensorTable,
) -> redeem_onnx::Result<OnnxGraph> {
    let model_dim = metadata.model.peptide.model_dim;
    let tokens = metadata.model.peptide.max_sequence_len + 4;
    for (name, expected) in [
        ("output.residue_norm.weight", vec![model_dim]),
        ("output.residue_norm.bias", vec![model_dim]),
    ] {
        let tensor = tensors
            .tensor(name)
            .map_err(|error| redeem_onnx::Error::InvalidGraph(error.to_string()))?;
        if tensor.dims() != expected.as_slice() {
            return Err(redeem_onnx::Error::InvalidGraph(format!(
                "{name} has shape {:?}, expected {expected:?}",
                tensor.dims()
            )));
        }
    }

    let mut graph = OnnxGraph::new("redeem_foundation_output_normalization");
    graph.add_input(
        "hidden",
        TensorElementType::Float32,
        Shape::from_dims([
            Dim::from("batch"),
            Dim::from("tokens"),
            Dim::from(model_dim),
        ]),
    );
    graph.add_input(
        "token_mask",
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch"), Dim::from("tokens")]),
    );
    for name in ["output.residue_norm.weight", "output.residue_norm.bias"] {
        graph.add_initializer(
            tensors
                .initializer(name, name)
                .map_err(|error| redeem_onnx::Error::InvalidGraph(error.to_string()))?,
        );
    }
    add_raw_node(
        &mut graph,
        "LayerNormalization",
        "normalized_hidden",
        vec![
            "hidden".into(),
            "output.residue_norm.weight".into(),
            "output.residue_norm.bias".into(),
        ],
        vec![
            Attribute::int("axis", -1),
            Attribute::float("epsilon", 1e-5),
        ],
    );
    let mask = ops::unsqueeze_axes(
        &mut graph,
        Value::new(
            "token_mask",
            TensorElementType::Float32,
            Shape::from_dims([Dim::from("batch"), Dim::from("tokens")]),
        ),
        &[2],
        "token_mask_expanded",
    )?;
    let output = ops::mul(
        &mut graph,
        Value::new(
            "normalized_hidden",
            TensorElementType::Float32,
            Shape::from_dims([
                Dim::from("batch"),
                Dim::from("tokens"),
                Dim::from(model_dim),
            ]),
        ),
        mask,
        "output_hidden",
    )?;
    graph.add_output(Value::new(
        output.name,
        TensorElementType::Float32,
        Shape::from_dims([
            Dim::from("batch"),
            Dim::from("tokens"),
            Dim::from(model_dim),
        ]),
    ));
    Ok(graph)
}

/// Build the inference-time feed-forward sublayer of one native specialist Transformer block.
///
/// This is deliberately a bounded composition slice. It implements the exact pre-norm
/// residual/feed-forward/mask equation used by `PeptideTransformerBlock`, while leaving the
/// attention sublayer as an explicit graph boundary until its complete specialist context is
/// available. `namespace` must be a native checkpoint prefix such as
/// `specialists.ms2.context_transformer.0` or `specialists.ms2.fragment_transformer.0`.

pub fn build_foundation_rt_head_graph(
    metadata: &FoundationCheckpointMetadata,
    initializers: &FoundationExportInitializers,
) -> redeem_onnx::Result<OnnxGraph> {
    let model_dim = metadata.model.peptide.model_dim;
    if initializers.rt_weight.len() != model_dim {
        return Err(redeem_onnx::Error::InvalidGraph(format!(
            "RT weight has {} values, expected {model_dim}",
            initializers.rt_weight.len()
        )));
    }
    if initializers.rt_bias.len() != 1 {
        return Err(redeem_onnx::Error::InvalidGraph(format!(
            "RT bias has {} values, expected 1",
            initializers.rt_bias.len()
        )));
    }

    let mut graph = OnnxGraph::new("redeem_foundation_rt_head");
    let representation = graph.add_input(
        "peptide_representation",
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch"), Dim::from(model_dim)]),
    );
    add_initializer(
        &mut graph,
        "heads.rt.weight",
        &[1, model_dim],
        &initializers.rt_weight,
    );
    add_initializer(&mut graph, "heads.rt.bias", &[1], &initializers.rt_bias);
    let output = ops::linear(
        &mut graph,
        representation,
        "heads.rt.weight",
        Some("heads.rt.bias"),
        "rt",
    )?;
    graph.add_output(Value::new(
        output.name,
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch"), Dim::from(1usize)]),
    ));
    Ok(graph)
}

/// Build the native RT specialist from the post-interaction task-token boundary.
///
/// The input hidden state is `[batch, 4+L, model_dim]`; task token zero is the RT
/// representation. The explicit context is the six-element native specialist scalar
/// contract, already assembled by the caller.
pub fn build_foundation_rt_specialist_graph(
    metadata: &FoundationCheckpointMetadata,
    tensors: &FoundationTensorTable,
) -> redeem_onnx::Result<OnnxGraph> {
    let model_dim = metadata.model.peptide.model_dim;
    let hidden_dim = metadata.model.specialists.mlp_hidden_dim;
    let bottleneck_dim = metadata.model.specialists.mlp_bottleneck_dim;
    let names = [
        (
            "specialists.rt.hidden.weight",
            vec![hidden_dim as i64, (2 * model_dim + 6) as i64],
        ),
        ("specialists.rt.hidden.bias", vec![hidden_dim as i64]),
        (
            "specialists.rt.bottleneck.weight",
            vec![bottleneck_dim as i64, hidden_dim as i64],
        ),
        (
            "specialists.rt.bottleneck.bias",
            vec![bottleneck_dim as i64],
        ),
        (
            "specialists.rt.output.weight",
            vec![1, bottleneck_dim as i64],
        ),
        ("specialists.rt.output.bias", vec![1]),
    ];
    let mut initializers = Vec::with_capacity(names.len());
    for (name, expected) in names {
        let initializer = tensors
            .initializer(name, name)
            .map_err(|error| redeem_onnx::Error::InvalidGraph(error.to_string()))?;
        if initializer.dims != expected {
            return Err(redeem_onnx::Error::InvalidGraph(format!(
                "RT specialist tensor `{name}` has shape {:?}, expected {:?}",
                initializer.dims, expected
            )));
        }
        initializers.push(initializer);
    }

    let mut graph = OnnxGraph::new("redeem_foundation_rt_specialist");
    let hidden = graph.add_input(
        "hidden",
        TensorElementType::Float32,
        Shape::from_dims([
            Dim::from("batch"),
            Dim::from("task_and_sequence"),
            Dim::from(model_dim),
        ]),
    );
    let context = graph.add_input(
        "rt_context",
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch"), Dim::from(6usize)]),
    );
    for initializer in initializers {
        graph.add_initializer(initializer);
    }
    let rt_token = ops::slice_i64(
        &mut graph,
        hidden.clone(),
        &[0],
        &[1],
        Some(&[1]),
        None,
        "rt_token",
    )?;
    let rt_token = ops::squeeze_axes(&mut graph, rt_token, &[1], "rt_representation")?;
    let global_token = ops::slice_i64(
        &mut graph,
        hidden,
        &[3],
        &[4],
        Some(&[1]),
        None,
        "global_token",
    )?;
    let global_token = ops::squeeze_axes(&mut graph, global_token, &[1], "peptide_representation")?;
    let features = ops::concat(&mut graph, &[rt_token, global_token], 1, "rt_features_base")?;
    let features = ops::concat(&mut graph, &[features, context], 1, "rt_features")?;
    let hidden = ops::linear(
        &mut graph,
        features,
        "specialists.rt.hidden.weight",
        Some("specialists.rt.hidden.bias"),
        "rt_hidden",
    )?;
    let hidden = ops::relu(&mut graph, hidden, "rt_hidden_relu")?;
    let hidden = ops::linear(
        &mut graph,
        hidden,
        "specialists.rt.bottleneck.weight",
        Some("specialists.rt.bottleneck.bias"),
        "rt_bottleneck",
    )?;
    let hidden = ops::relu(&mut graph, hidden, "rt_bottleneck_relu")?;
    let output = ops::linear(
        &mut graph,
        hidden,
        "specialists.rt.output.weight",
        Some("specialists.rt.output.bias"),
        "rt",
    )?;
    graph.add_output(Value::new(
        output.name,
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch"), Dim::from(1usize)]),
    ));
    Ok(graph)
}

/// Build the safe post-context boundary of the native MS2 specialist.
///
/// Inputs are the residue states after the specialist context transformer and the shared MS2
/// task representation. The specialist context/fragment transformer blocks, fragment-token
/// branch, and residual blend are intentionally outside this graph because this exporter does
/// not yet lower those blocks exactly. The emitted head is nevertheless numerical: it uses the
/// checkpoint's fragment projection, presence/intensity heads, native sigmoid/factorization, and
/// cleavage mask, returning `[batch, cleavage, channels]`.
pub fn build_foundation_ms2_specialist_head_graph(
    metadata: &FoundationCheckpointMetadata,
    tensors: &FoundationTensorTable,
) -> redeem_onnx::Result<OnnxGraph> {
    let d = metadata.model.peptide.model_dim;
    let channels = metadata.model.peptide.ms2_fragment_channels;
    let specs = [
        (
            "specialists.ms2.fragment_projection.weight",
            vec![d as i64, (3 * d) as i64],
        ),
        ("specialists.ms2.fragment_projection.bias", vec![d as i64]),
        (
            "specialists.ms2.presence.weight",
            vec![channels as i64, d as i64],
        ),
        ("specialists.ms2.presence.bias", vec![channels as i64]),
        (
            "specialists.ms2.intensity.weight",
            vec![channels as i64, d as i64],
        ),
        ("specialists.ms2.intensity.bias", vec![channels as i64]),
    ];
    let mut graph = OnnxGraph::new("redeem_foundation_ms2_specialist_head");
    let residues = graph.add_input(
        "contextual_residue_embeddings",
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch"), Dim::from("sequence"), Dim::from(d)]),
    );
    let task = graph.add_input(
        "ms2_embedding",
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch"), Dim::from(d)]),
    );
    let cleavage_mask = graph.add_input(
        "cleavage_mask",
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch"), Dim::from("cleavage")]),
    );
    for (name, expected) in specs {
        let initializer = tensors
            .initializer(name, name)
            .map_err(|e| redeem_onnx::Error::InvalidGraph(e.to_string()))?;
        if initializer.dims != expected {
            return Err(redeem_onnx::Error::InvalidGraph(format!(
                "{name} has shape {:?}, expected {expected:?}",
                initializer.dims
            )));
        }
        graph.add_initializer(initializer);
    }
    let left = add_runtime_end_slice(
        &mut graph,
        &residues,
        0,
        1,
        &residues,
        "left_residues",
        Shape::from_dims([Dim::from("batch"), Dim::from("cleavage"), Dim::from(d)]),
        true,
    );
    let right = add_runtime_end_slice(
        &mut graph,
        &residues,
        1,
        1,
        &residues,
        "right_residues",
        Shape::from_dims([Dim::from("batch"), Dim::from("cleavage"), Dim::from(d)]),
        false,
    );
    let task = ops::unsqueeze_axes(&mut graph, task, &[1], "ms2_task_expanded")?;
    graph.add_initializer(
        TensorData::from_i64("ms2_task_batch_index", &[1], &[0])
            .map_err(|e| redeem_onnx::Error::InvalidGraph(e.to_string()))?,
    );
    graph.add_initializer(
        TensorData::from_i64("ms2_task_cleavage_index", &[], &[1])
            .map_err(|e| redeem_onnx::Error::InvalidGraph(e.to_string()))?,
    );
    graph.add_initializer(
        TensorData::from_i64("ms2_task_shape_dim", &[1], &[d as i64])
            .map_err(|e| redeem_onnx::Error::InvalidGraph(e.to_string()))?,
    );
    add_raw_node(
        &mut graph,
        "Shape",
        "ms2_task_input_shape",
        vec!["ms2_task_expanded".into()],
        vec![],
    );
    add_raw_node(
        &mut graph,
        "Gather",
        "ms2_task_batch_dim",
        vec!["ms2_task_input_shape".into(), "ms2_task_batch_index".into()],
        vec![Attribute::int("axis", 0)],
    );
    add_raw_node(
        &mut graph,
        "Shape",
        "ms2_cleavage_shape",
        vec![cleavage_mask.name.clone()],
        vec![],
    );
    add_raw_node(
        &mut graph,
        "Gather",
        "ms2_cleavage_dim",
        vec![
            "ms2_cleavage_shape".into(),
            "ms2_task_cleavage_index".into(),
        ],
        vec![Attribute::int("axis", 0)],
    );
    graph.add_initializer(
        TensorData::from_i64("ms2_cleavage_unsqueeze_axes", &[1], &[0])
            .map_err(|e| redeem_onnx::Error::InvalidGraph(e.to_string()))?,
    );
    add_raw_node(
        &mut graph,
        "Unsqueeze",
        "ms2_cleavage_dim_vector",
        vec![
            "ms2_cleavage_dim".into(),
            "ms2_cleavage_unsqueeze_axes".into(),
        ],
        vec![],
    );
    add_raw_node(
        &mut graph,
        "Concat",
        "ms2_task_shape",
        vec![
            "ms2_task_batch_dim".into(),
            "ms2_cleavage_dim_vector".into(),
            "ms2_task_shape_dim".into(),
        ],
        vec![Attribute::int("axis", 0)],
    );
    add_raw_node(
        &mut graph,
        "Expand",
        "ms2_task_broadcast",
        vec![task.name.clone(), "ms2_task_shape".into()],
        vec![],
    );
    let task = Value::new(
        "ms2_task_broadcast",
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch"), Dim::from("cleavage"), Dim::from(d)]),
    );
    let features = ops::concat(&mut graph, &[left, right, task], 2, "fragment_features")?;
    add_raw_node(
        &mut graph,
        "Transpose",
        "fragment_projection_weight_t",
        vec!["specialists.ms2.fragment_projection.weight".into()],
        vec![Attribute::ints("perm", vec![1, 0])],
    );
    add_raw_node(
        &mut graph,
        "MatMul",
        "fragment_projection_matmul",
        vec![features.name.clone(), "fragment_projection_weight_t".into()],
        vec![],
    );
    add_raw_node(
        &mut graph,
        "Add",
        "fragment_projection",
        vec![
            "fragment_projection_matmul".into(),
            "specialists.ms2.fragment_projection.bias".into(),
        ],
        vec![],
    );
    let features = Value::new(
        "fragment_projection",
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch"), Dim::from("cleavage"), Dim::from(d)]),
    );
    graph.add_value_info(Value::new(
        "fragment_projection",
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch"), Dim::from("cleavage"), Dim::from(d)]),
    ));
    let mut features = features;
    for index in 0..metadata.model.specialists.ms2_fragment_layers {
        let block = build_foundation_ms2_transformer_graph(metadata, tensors, false, index)?;
        let output_name = format!("fragment_transformer_{index}");
        compose_fragment(
            &mut graph,
            &block,
            &output_name,
            HashMap::from([
                ("hidden".into(), features.name),
                ("token_mask".into(), cleavage_mask.name.clone()),
            ]),
            HashMap::from([("masked".into(), output_name.clone())]),
        );
        graph.add_value_info(Value::new(
            output_name.clone(),
            TensorElementType::Float32,
            Shape::from_dims([Dim::from("batch"), Dim::from("cleavage"), Dim::from(d)]),
        ));
        features = Value::new(
            output_name,
            TensorElementType::Float32,
            Shape::from_dims([Dim::from("batch"), Dim::from("cleavage"), Dim::from(d)]),
        );
    }
    let fragment_hidden_name = features.name.clone();
    add_raw_node(
        &mut graph,
        "Transpose",
        "presence_weight_t",
        vec!["specialists.ms2.presence.weight".into()],
        vec![Attribute::ints("perm", vec![1, 0])],
    );
    add_raw_node(
        &mut graph,
        "MatMul",
        "presence_logits_matmul",
        vec![features.name.clone(), "presence_weight_t".into()],
        vec![],
    );
    add_raw_node(
        &mut graph,
        "Add",
        "presence_logits",
        vec![
            "presence_logits_matmul".into(),
            "specialists.ms2.presence.bias".into(),
        ],
        vec![],
    );
    let presence_logits = Value::new(
        "presence_logits",
        TensorElementType::Float32,
        Shape::from_dims([
            Dim::from("batch"),
            Dim::from("cleavage"),
            Dim::from(channels),
        ]),
    );
    let presence = ops::sigmoid(&mut graph, presence_logits, "presence")?;
    add_raw_node(
        &mut graph,
        "Transpose",
        "intensity_weight_t",
        vec!["specialists.ms2.intensity.weight".into()],
        vec![Attribute::ints("perm", vec![1, 0])],
    );
    add_raw_node(
        &mut graph,
        "MatMul",
        "intensity_logits_matmul",
        vec![features.name, "intensity_weight_t".into()],
        vec![],
    );
    add_raw_node(
        &mut graph,
        "Add",
        "intensity_logits",
        vec![
            "intensity_logits_matmul".into(),
            "specialists.ms2.intensity.bias".into(),
        ],
        vec![],
    );
    let intensity_logits = Value::new(
        "intensity_logits",
        TensorElementType::Float32,
        Shape::from_dims([
            Dim::from("batch"),
            Dim::from("cleavage"),
            Dim::from(channels),
        ]),
    );
    let intensity = match metadata.model.peptide.ms2_output_activation {
        FoundationMs2OutputActivation::Relu => {
            ops::relu(&mut graph, intensity_logits, "intensity")?
        }
        FoundationMs2OutputActivation::Softplus => {
            add_stable_softplus(&mut graph, "ms2", "intensity_logits", "intensity")?;
            Value::new(
                "intensity",
                TensorElementType::Float32,
                Shape::from_dims([
                    Dim::from("batch"),
                    Dim::from("cleavage"),
                    Dim::from(channels),
                ]),
            )
        }
    };
    let prediction = ops::mul(&mut graph, presence, intensity, "factorized_ms2")?;
    let mask = ops::unsqueeze_axes(&mut graph, cleavage_mask, &[2], "cleavage_mask_expanded")?;
    let output = ops::mul(&mut graph, prediction.clone(), mask, "ms2")?;
    graph.add_output(Value::new(
        prediction.name,
        TensorElementType::Float32,
        Shape::from_dims([
            Dim::from("batch"),
            Dim::from("cleavage"),
            Dim::from(channels),
        ]),
    ));
    graph.add_output(Value::new(
        fragment_hidden_name,
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch"), Dim::from("cleavage"), Dim::from(d)]),
    ));
    graph.add_output(Value::new(
        output.name,
        TensorElementType::Float32,
        Shape::from_dims([
            Dim::from("batch"),
            Dim::from("cleavage"),
            Dim::from(channels),
        ]),
    ));
    Ok(graph)
}

/// Build the checkpoint-backed native pair-aware CCS specialist.
///
/// This lowers the native pair-aware CCS specialist, including its mobility Transformer blocks.
/// The block order is important: native inference fuses pair and physics features, applies input
/// normalization and residue masking, and only then runs the mobility Transformer stack.
pub fn build_foundation_ccs_specialist_graph(
    metadata: &FoundationCheckpointMetadata,
    tensors: &FoundationTensorTable,
) -> redeem_onnx::Result<OnnxGraph> {
    if metadata.model.specialists.mobility_length_mass {
        return Err(redeem_onnx::Error::InvalidGraph(
            "native CCS export does not support the mobility_length_mass prior; refusing to emit a graph that drops it".into(),
        ));
    }
    let d = metadata.model.peptide.model_dim;
    let h = metadata.model.specialists.mlp_hidden_dim;
    let b = metadata.model.specialists.mlp_bottleneck_dim;
    let sequence = metadata.model.peptide.max_sequence_len;
    let tokens = sequence + 4;
    let p = metadata.model.peptide.pair_dim() as i64;
    let specs = [
        (
            "specialists.mobility_ccs.physics_projection.weight",
            vec![d as i64, 6],
        ),
        (
            "specialists.mobility_ccs.physics_projection.bias",
            vec![d as i64],
        ),
        (
            "specialists.mobility_ccs.physics_pair_gate.weight",
            vec![p, 6],
        ),
        ("specialists.mobility_ccs.physics_pair_gate.bias", vec![p]),
        (
            "specialists.mobility_ccs.mobility_to_residue.weight",
            vec![d as i64, p],
        ),
        (
            "specialists.mobility_ccs.mobility_to_residue.bias",
            vec![d as i64],
        ),
        (
            "specialists.mobility_ccs.residue_to_mobility.weight",
            vec![d as i64, p],
        ),
        (
            "specialists.mobility_ccs.residue_to_mobility.bias",
            vec![d as i64],
        ),
        (
            "specialists.mobility_ccs.residue_pair.weight",
            vec![d as i64, p],
        ),
        ("specialists.mobility_ccs.residue_pair.bias", vec![d as i64]),
        (
            "specialists.mobility_ccs.pair_global.weight",
            vec![d as i64, p],
        ),
        ("specialists.mobility_ccs.pair_global.bias", vec![d as i64]),
        ("specialists.mobility_ccs.input_norm.weight", vec![d as i64]),
        ("specialists.mobility_ccs.input_norm.bias", vec![d as i64]),
        (
            "specialists.mobility_ccs.hidden.weight",
            vec![h as i64, (4 * d + 6) as i64],
        ),
        ("specialists.mobility_ccs.hidden.bias", vec![h as i64]),
        (
            "specialists.mobility_ccs.bottleneck.weight",
            vec![b as i64, h as i64],
        ),
        ("specialists.mobility_ccs.bottleneck.bias", vec![b as i64]),
        ("specialists.mobility_ccs.output.weight", vec![1, b as i64]),
        ("specialists.mobility_ccs.output.bias", vec![1]),
    ];
    let mut graph = OnnxGraph::new("redeem_foundation_ccs_specialist");
    let ccs_embedding = graph.add_input(
        "ccs_embedding",
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch"), Dim::from(d)]),
    );
    let global_embedding = graph.add_input(
        "global_embedding",
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch"), Dim::from(d)]),
    );
    let residues = graph.add_input(
        "residue_embeddings",
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch"), Dim::from("sequence"), Dim::from(d)]),
    );
    let pair = graph.add_input(
        "pair_embeddings",
        TensorElementType::Float32,
        Shape::from_dims([
            Dim::from("batch"),
            Dim::from("task_and_sequence"),
            Dim::from("task_and_sequence"),
            Dim::from(metadata.model.peptide.pair_dim()),
        ]),
    );
    let residue_mask = graph.add_input(
        "residue_mask",
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch"), Dim::from("sequence")]),
    );
    let context = graph.add_input(
        "ccs_context",
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch"), Dim::from(6usize)]),
    );
    for (name, expected) in specs {
        let init = tensors
            .initializer(name, name)
            .map_err(|e| redeem_onnx::Error::InvalidGraph(e.to_string()))?;
        if init.dims != expected {
            return Err(redeem_onnx::Error::InvalidGraph(format!(
                "{name} has shape {:?}, expected {expected:?}",
                init.dims
            )));
        }
        graph.add_initializer(init);
    }
    let mobility_out = ops::slice_i64(
        &mut graph,
        pair.clone(),
        &[1, 4],
        &[2, tokens as i64],
        Some(&[1, 2]),
        None,
        "mobility_to_residue",
    )?;
    let mobility_out = ops::squeeze_axes(
        &mut graph,
        mobility_out,
        &[1],
        "mobility_to_residue_squeezed",
    )?;
    let mobility_in = ops::slice_i64(
        &mut graph,
        pair.clone(),
        &[4, 1],
        &[tokens as i64, 2],
        Some(&[1, 2]),
        None,
        "residue_to_mobility",
    )?;
    let mobility_in = ops::squeeze_axes(
        &mut graph,
        mobility_in,
        &[2],
        "residue_to_mobility_squeezed",
    )?;
    let residue_pair = ops::slice_i64(
        &mut graph,
        pair,
        &[4, 4],
        &[tokens as i64, tokens as i64],
        Some(&[1, 2]),
        None,
        "residue_pair",
    )?;
    let pair_sum = ops::reduce_sum_axes(&mut graph, residue_pair, &[2], false, "pair_sum")?;
    let count = ops::reduce_sum_axes(
        &mut graph,
        residue_mask.clone(),
        &[1],
        false,
        "residue_count_raw",
    )?;
    // Native specialists clamp the residue count to at least one; an all-zero mask must not
    // divide by zero.
    graph.add_initializer(
        TensorData::from_f32("residue_count_floor", &[], &[1.0])
            .map_err(|e| redeem_onnx::Error::InvalidGraph(e.to_string()))?,
    );
    add_raw_node(
        &mut graph,
        "Max",
        "residue_count",
        vec![count.name.clone(), "residue_count_floor".into()],
        vec![],
    );
    let count = Value::new("residue_count", count.elem_type, count.shape.clone());
    let count_expanded =
        ops::unsqueeze_axes(&mut graph, count.clone(), &[1, 2], "residue_count_expanded")?;
    let pair_summary = ops::div(&mut graph, pair_sum, count_expanded, "pair_summary_mean")?;
    let mask3 = ops::unsqueeze_axes(
        &mut graph,
        residue_mask.clone(),
        &[2],
        "residue_mask_expanded",
    )?;
    let pair_summary = ops::mul(
        &mut graph,
        pair_summary,
        mask3.clone(),
        "pair_summary_masked",
    )?;
    let gate_logits = ops::linear(
        &mut graph,
        context.clone(),
        "specialists.mobility_ccs.physics_pair_gate.weight",
        Some("specialists.mobility_ccs.physics_pair_gate.bias"),
        "pair_gate",
    )?;
    let gate = ops::sigmoid(&mut graph, gate_logits, "pair_gate_sigmoid")?;
    let gate = ops::unsqueeze_axes(&mut graph, gate, &[1], "pair_gate_expanded")?;
    let pair_summary = ops::mul(&mut graph, pair_summary, gate.clone(), "gated_pair_summary")?;
    let gated_mobility_out =
        ops::mul(&mut graph, mobility_out, gate.clone(), "gated_mobility_out")?;
    add_raw_node(
        &mut graph,
        "Transpose",
        "mobility_to_residue_weight_t",
        vec!["specialists.mobility_ccs.mobility_to_residue.weight".into()],
        vec![Attribute::ints("perm", vec![1, 0])],
    );
    add_raw_node(
        &mut graph,
        "MatMul",
        "mobility_out_matmul",
        vec![
            gated_mobility_out.name,
            "mobility_to_residue_weight_t".into(),
        ],
        vec![],
    );
    add_raw_node(
        &mut graph,
        "Add",
        "mobility_out_projected",
        vec![
            "mobility_out_matmul".into(),
            "specialists.mobility_ccs.mobility_to_residue.bias".into(),
        ],
        vec![],
    );
    let mobility_out = Value::new(
        "mobility_out_projected",
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch"), Dim::from(1usize), Dim::from(d)]),
    );
    let gated_mobility_in = ops::mul(&mut graph, mobility_in, gate, "gated_mobility_in")?;
    add_raw_node(
        &mut graph,
        "Transpose",
        "residue_to_mobility_weight_t",
        vec!["specialists.mobility_ccs.residue_to_mobility.weight".into()],
        vec![Attribute::ints("perm", vec![1, 0])],
    );
    add_raw_node(
        &mut graph,
        "MatMul",
        "mobility_in_matmul",
        vec![
            gated_mobility_in.name,
            "residue_to_mobility_weight_t".into(),
        ],
        vec![],
    );
    add_raw_node(
        &mut graph,
        "Add",
        "mobility_in_projected",
        vec![
            "mobility_in_matmul".into(),
            "specialists.mobility_ccs.residue_to_mobility.bias".into(),
        ],
        vec![],
    );
    let mobility_in = Value::new(
        "mobility_in_projected",
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch"), Dim::from(1usize), Dim::from(d)]),
    );
    add_raw_node(
        &mut graph,
        "Transpose",
        "residue_pair_weight_t",
        vec!["specialists.mobility_ccs.residue_pair.weight".into()],
        vec![Attribute::ints("perm", vec![1, 0])],
    );
    add_raw_node(
        &mut graph,
        "MatMul",
        "pair_residue_matmul",
        vec![pair_summary.name.clone(), "residue_pair_weight_t".into()],
        vec![],
    );
    add_raw_node(
        &mut graph,
        "Add",
        "pair_residue",
        vec![
            "pair_residue_matmul".into(),
            "specialists.mobility_ccs.residue_pair.bias".into(),
        ],
        vec![],
    );
    let pair_residue = Value::new(
        "pair_residue",
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch"), Dim::from("sequence"), Dim::from(d)]),
    );
    let physics = ops::linear(
        &mut graph,
        context,
        "specialists.mobility_ccs.physics_projection.weight",
        Some("specialists.mobility_ccs.physics_projection.bias"),
        "physics",
    )?;
    let physics = ops::unsqueeze_axes(&mut graph, physics, &[1], "physics_expanded")?;
    let hidden = ops::add(&mut graph, residues, pair_residue, "ccs_residue_pair_added")?;
    let hidden = ops::add(
        &mut graph,
        hidden,
        mobility_out,
        "ccs_directional_out_added",
    )?;
    let hidden = ops::add(&mut graph, hidden, mobility_in, "ccs_directional_in_added")?;
    let hidden = ops::add(&mut graph, hidden, physics, "ccs_physics_added")?;
    add_raw_node(
        &mut graph,
        "LayerNormalization",
        "ccs_input_norm",
        vec![
            hidden.name,
            "specialists.mobility_ccs.input_norm.weight".into(),
            "specialists.mobility_ccs.input_norm.bias".into(),
        ],
        vec![
            Attribute::int("axis", -1),
            Attribute::float("epsilon", 1e-5),
        ],
    );
    let mut hidden = Value::new(
        "ccs_input_norm",
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch"), Dim::from("sequence"), Dim::from(d)]),
    );
    hidden = ops::mul(&mut graph, hidden, mask3, "ccs_masked_hidden")?;
    for index in 0..metadata.model.specialists.mobility_layers {
        let transformer = build_foundation_mobility_transformer_graph(metadata, tensors, index)?;
        let output = format!("ccs_mobility_hidden_{index}");
        compose_fragment(
            &mut graph,
            &transformer,
            &format!("ccs_mobility_transformer_{index}"),
            HashMap::from([
                ("hidden".into(), hidden.name.clone()),
                ("token_mask".into(), residue_mask.name.clone()),
            ]),
            HashMap::from([("masked".into(), output.clone())]),
        );
        hidden = Value::new(
            output,
            TensorElementType::Float32,
            Shape::from_dims([Dim::from("batch"), Dim::from("sequence"), Dim::from(d)]),
        );
    }
    let pooled_sum = ops::reduce_sum_axes(&mut graph, hidden, &[1], false, "ccs_residue_sum")?;
    let count_2d = ops::unsqueeze_axes(&mut graph, count.clone(), &[1], "ccs_count_2d")?;
    let pooled = ops::div(&mut graph, pooled_sum, count_2d, "ccs_residue_mean")?;
    let pair_global = ops::reduce_sum_axes(&mut graph, pair_summary, &[1], false, "ccs_pair_sum")?;
    let pair_count_2d = ops::unsqueeze_axes(&mut graph, count, &[1], "ccs_pair_count_2d")?;
    let pair_global = ops::div(&mut graph, pair_global, pair_count_2d, "ccs_pair_mean")?;
    let pair_global = ops::linear(
        &mut graph,
        pair_global,
        "specialists.mobility_ccs.pair_global.weight",
        Some("specialists.mobility_ccs.pair_global.bias"),
        "ccs_pair_global",
    )?;
    let context_features = Value::new(
        "ccs_context",
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch"), Dim::from(6usize)]),
    );
    let features = ops::concat(
        &mut graph,
        &[
            ccs_embedding,
            global_embedding,
            pooled,
            pair_global,
            context_features,
        ],
        1,
        "ccs_features",
    )?;
    let ccs_hidden_linear = ops::linear(
        &mut graph,
        features,
        "specialists.mobility_ccs.hidden.weight",
        Some("specialists.mobility_ccs.hidden.bias"),
        "ccs_hidden",
    )?;
    let hidden = ops::relu(&mut graph, ccs_hidden_linear, "ccs_hidden_relu")?;
    let ccs_bottleneck_linear = ops::linear(
        &mut graph,
        hidden,
        "specialists.mobility_ccs.bottleneck.weight",
        Some("specialists.mobility_ccs.bottleneck.bias"),
        "ccs_bottleneck",
    )?;
    let hidden = ops::relu(&mut graph, ccs_bottleneck_linear, "ccs_bottleneck_relu")?;
    let output = ops::linear(
        &mut graph,
        hidden,
        "specialists.mobility_ccs.output.weight",
        Some("specialists.mobility_ccs.output.bias"),
        "ccs",
    )?;
    graph.add_output(Value::new(
        output.name,
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch"), Dim::from(1usize)]),
    ));
    Ok(graph)
}

