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
use super::{chemistry::*, composed::*, context::*, forward::*, heads::*, lowering::*, pair::*, tensor_table::*};

pub fn build_foundation_transformer_feed_forward_graph(
    metadata: &FoundationCheckpointMetadata,
    tensors: &FoundationTensorTable,
    namespace: &str,
) -> redeem_onnx::Result<OnnxGraph> {
    let model_dim = metadata.model.peptide.model_dim;
    let ff_dim = metadata.model.peptide.transformer_ff_dim;
    let names = [
        (format!("{namespace}.ff_norm.weight"), vec![model_dim]),
        (format!("{namespace}.ff_norm.bias"), vec![model_dim]),
        (format!("{namespace}.ff_in.weight"), vec![ff_dim, model_dim]),
        (format!("{namespace}.ff_in.bias"), vec![ff_dim]),
        (
            format!("{namespace}.ff_out.weight"),
            vec![model_dim, ff_dim],
        ),
        (format!("{namespace}.ff_out.bias"), vec![model_dim]),
    ];
    let mut graph = OnnxGraph::new("redeem_foundation_transformer_feed_forward");
    let hidden = graph.add_input(
        "hidden",
        TensorElementType::Float32,
        Shape::from_dims([
            Dim::from("batch"),
            Dim::from("sequence"),
            Dim::from(model_dim),
        ]),
    );
    let mask = graph.add_input(
        "mask",
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch"), Dim::from("sequence")]),
    );
    for (name, expected) in names {
        let initializer = tensors
            .initializer(&name, &name)
            .map_err(|error| redeem_onnx::Error::InvalidGraph(error.to_string()))?;
        if initializer.dims != expected.iter().map(|&dim| dim as i64).collect::<Vec<_>>() {
            return Err(redeem_onnx::Error::InvalidGraph(format!(
                "Transformer tensor `{name}` has shape {:?}, expected {expected:?}",
                initializer.dims
            )));
        }
        graph.add_initializer(initializer);
    }
    let normalized = ops::layer_normalization(
        &mut graph,
        hidden.clone(),
        format!("{namespace}.ff_norm.weight"),
        Some(format!("{namespace}.ff_norm.bias")),
        -1,
        1e-5,
        "ff_normalized",
    )?;
    let ff_in_weight = format!("{namespace}.ff_in.weight");
    let ff_in_bias = format!("{namespace}.ff_in.bias");
    // `ops::linear` lowers to rank-2 Gemm; this slice is rank-3, so use batched MatMul + bias.
    let ff = add_batched_linear(
        &mut graph,
        &normalized.name,
        &ff_in_weight,
        &ff_in_bias,
        "ff_in",
    );
    let ff = Value::new(
        ff,
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch"), Dim::from("sequence"), Dim::from(ff_dim)]),
    );
    let ff = ops::relu(&mut graph, ff, "ff_relu")?;
    let ff_out_weight = format!("{namespace}.ff_out.weight");
    let ff_out_bias = format!("{namespace}.ff_out.bias");
    let ff = add_batched_linear(&mut graph, &ff.name, &ff_out_weight, &ff_out_bias, "ff_out");
    let ff = Value::new(
        ff,
        TensorElementType::Float32,
        Shape::from_dims([
            Dim::from("batch"),
            Dim::from("sequence"),
            Dim::from(model_dim),
        ]),
    );
    let residual = ops::add(&mut graph, hidden, ff, "ff_residual")?;
    let mask = ops::unsqueeze_axes(&mut graph, mask, &[2], "mask_expanded")?;
    let output = ops::mul(&mut graph, residual, mask, "masked_hidden")?;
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

///
/// This is the opt-in hook intended for artifact packagers. Native training and inference do not
/// call it, and model internals remain private.

pub fn build_foundation_mobility_transformer_graph(
    metadata: &FoundationCheckpointMetadata,
    tensors: &FoundationTensorTable,
    index: usize,
) -> redeem_onnx::Result<OnnxGraph> {
    build_foundation_transformer_graph_with_namespace(
        metadata,
        tensors,
        "specialists.mobility_ccs.transformer",
        index,
    )
}

/// Build one exact native MS2 context or fragment Transformer block.
///
/// The namespace is selected from the serialized specialist configuration. No block is emitted
/// for a disabled path, and every parameter is required from the matching checkpoint namespace.
pub fn build_foundation_ms2_transformer_graph(
    metadata: &FoundationCheckpointMetadata,
    tensors: &FoundationTensorTable,
    context: bool,
    index: usize,
) -> redeem_onnx::Result<OnnxGraph> {
    let specialist = &metadata.model.specialists;
    if !specialist.enabled || !specialist.ms2 {
        return Err(redeem_onnx::Error::InvalidGraph(
            "native MS2 specialist is disabled in checkpoint configuration".into(),
        ));
    }
    let limit = if context {
        specialist.ms2_context_layers
    } else {
        specialist.ms2_fragment_layers
    };
    if index >= limit {
        return Err(redeem_onnx::Error::InvalidGraph(format!(
            "native MS2 {} transformer index {index} exceeds configured layer count {limit}",
            if context { "context" } else { "fragment" }
        )));
    }
    let namespace = if context {
        "specialists.ms2.context_transformer"
    } else {
        "specialists.ms2.fragment_transformer"
    };
    build_foundation_transformer_graph_with_namespace(metadata, tensors, namespace, index)
}

///
/// This is deliberately a boundary graph rather than an implicit splice into the CCS head:
/// the production specialist applies `transformer.{index}` to `[B,L,D]` states after
/// `ccs_input_norm`.  Every parameter is loaded from that exact checkpoint namespace and the
/// graph preserves the masked `[B,L,D]` contract.
pub(crate) fn build_foundation_transformer_graph_with_namespace(
    metadata: &FoundationCheckpointMetadata,
    tensors: &FoundationTensorTable,
    namespace: &str,
    index: usize,
) -> redeem_onnx::Result<OnnxGraph> {
    let d = metadata.model.peptide.model_dim;
    let heads = metadata.model.peptide.num_attention_heads;
    let ff = metadata.model.peptide.transformer_ff_dim;
    if d == 0 || heads == 0 || d % heads != 0 {
        return Err(redeem_onnx::Error::InvalidGraph(
            "mobility transformer requires positive divisible model dimensions".into(),
        ));
    }
    let h = d / heads;
    let sequence = if namespace.contains("fragment_transformer") {
        metadata.model.peptide.max_sequence_len.saturating_sub(1)
    } else {
        metadata.model.peptide.max_sequence_len
    };
    let names = [
        (
            format!("{namespace}.{index}.attention_norm.weight"),
            vec![d],
        ),
        (format!("{namespace}.{index}.attention_norm.bias"), vec![d]),
        (
            format!("{namespace}.{index}.attention.query.weight"),
            vec![d, d],
        ),
        (
            format!("{namespace}.{index}.attention.key.weight"),
            vec![d, d],
        ),
        (
            format!("{namespace}.{index}.attention.value.weight"),
            vec![d, d],
        ),
        (
            format!("{namespace}.{index}.attention.output.weight"),
            vec![d, d],
        ),
        (
            format!("{namespace}.{index}.attention.output.bias"),
            vec![d],
        ),
        (format!("{namespace}.{index}.ff_norm.weight"), vec![d]),
        (format!("{namespace}.{index}.ff_norm.bias"), vec![d]),
        (format!("{namespace}.{index}.ff_in.weight"), vec![ff, d]),
        (format!("{namespace}.{index}.ff_in.bias"), vec![ff]),
        (format!("{namespace}.{index}.ff_out.weight"), vec![d, ff]),
        (format!("{namespace}.{index}.ff_out.bias"), vec![d]),
    ];
    let mut graph = OnnxGraph::new(&format!(
        "redeem_foundation_transformer_{namespace}_{index}"
    ));
    graph.add_input(
        "hidden",
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch"), Dim::from("sequence"), Dim::from(d)]),
    );
    graph.add_input(
        "token_mask",
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch"), Dim::from("sequence")]),
    );
    for (name, expected) in names {
        let init = tensors
            .initializer(name.as_str(), name.as_str())
            .map_err(|e| redeem_onnx::Error::InvalidGraph(e.to_string()))?;
        if init.dims != expected.iter().map(|v| *v as i64).collect::<Vec<_>>() {
            return Err(redeem_onnx::Error::InvalidGraph(format!(
                "{name} has shape {:?}, expected {expected:?}",
                init.dims
            )));
        }
        graph.add_initializer(init);
    }
    for (name, values) in [
        ("shape.flat", vec![-1, d as i64]),
        ("shape.heads_tail", vec![heads as i64, h as i64]),
    ] {
        graph.add_initializer(
            TensorData::from_i64(name, &[values.len() as i64], &values)
                .map_err(|e| redeem_onnx::Error::InvalidGraph(e.to_string()))?,
        );
    }
    graph.add_initializer(
        TensorData::from_i64("shape.batch_index", &[], &[0])
            .map_err(|e| redeem_onnx::Error::InvalidGraph(e.to_string()))?,
    );
    graph.add_initializer(
        TensorData::from_i64("shape.sequence_index", &[], &[1])
            .map_err(|e| redeem_onnx::Error::InvalidGraph(e.to_string()))?,
    );
    graph.add_initializer(
        TensorData::from_i64("shape.axes", &[1], &[0])
            .map_err(|e| redeem_onnx::Error::InvalidGraph(e.to_string()))?,
    );
    add_raw_node(
        &mut graph,
        "Shape",
        "shape.input",
        vec!["hidden".into()],
        vec![],
    );
    for (name, index) in [
        ("shape.batch", "shape.batch_index"),
        ("shape.sequence", "shape.sequence_index"),
    ] {
        add_raw_node(
            &mut graph,
            "Gather",
            name,
            vec!["shape.input".into(), index.into()],
            vec![Attribute::int("axis", 0)],
        );
        add_raw_node(
            &mut graph,
            "Unsqueeze",
            &format!("{name}_vec"),
            vec![name.into(), "shape.axes".into()],
            vec![],
        );
    }
    add_raw_node(
        &mut graph,
        "Concat",
        "shape.hidden",
        vec![
            "shape.batch_vec".into(),
            "shape.sequence_vec".into(),
            format!("{namespace}.shape_dim"),
        ]
        .into_iter()
        .collect(),
        vec![Attribute::int("axis", 0)],
    );
    graph.add_initializer(
        TensorData::from_i64(&format!("{namespace}.shape_dim"), &[1], &[d as i64])
            .map_err(|e| redeem_onnx::Error::InvalidGraph(e.to_string()))?,
    );
    add_raw_node(
        &mut graph,
        "Concat",
        "shape.heads",
        vec![
            "shape.batch_vec".into(),
            "shape.sequence_vec".into(),
            format!("{namespace}.heads_dim"),
            format!("{namespace}.head_dim"),
        ],
        vec![Attribute::int("axis", 0)],
    );
    graph.add_initializer(
        TensorData::from_i64(&format!("{namespace}.heads_dim"), &[1], &[heads as i64])
            .map_err(|e| redeem_onnx::Error::InvalidGraph(e.to_string()))?,
    );
    graph.add_initializer(
        TensorData::from_i64(&format!("{namespace}.head_dim"), &[1], &[h as i64])
            .map_err(|e| redeem_onnx::Error::InvalidGraph(e.to_string()))?,
    );
    for (name, value) in [
        ("scale", (h as f32).sqrt()),
        ("one", 1.0),
        ("neg_inf", -10_000.0),
    ] {
        graph.add_initializer(
            TensorData::from_f32(name, &[], &[value])
                .map_err(|e| redeem_onnx::Error::InvalidGraph(e.to_string()))?,
        );
    }
    for (name, value) in [("axis.1", 1i64), ("axis.2", 2i64)] {
        graph.add_initializer(
            TensorData::from_i64(name, &[1], &[value])
                .map_err(|e| redeem_onnx::Error::InvalidGraph(e.to_string()))?,
        );
    }
    let p = format!("{namespace}.{index}");
    macro_rules! raw { ($op:expr, $out:expr, [$($input:expr),+], [$($attr:expr),*]) => { add_raw_node(&mut graph, $op, $out, vec![$($input.into()),+], vec![$($attr),*]); }; }
    raw!(
        "LayerNormalization",
        "attn_norm",
        [
            "hidden",
            format!("{p}.attention_norm.weight"),
            format!("{p}.attention_norm.bias")
        ],
        [
            Attribute::int("axis", -1),
            Attribute::float("epsilon", 1e-5)
        ]
    );
    for qkv in ["query", "key", "value"] {
        raw!(
            "Transpose",
            &format!("{qkv}_weight_t"),
            [format!("{p}.attention.{qkv}.weight")],
            [Attribute::ints("perm", vec![1, 0])]
        );
        raw!(
            "MatMul",
            &format!("{qkv}_gemm"),
            ["attn_norm", format!("{qkv}_weight_t")],
            []
        );
        raw!(
            "Reshape",
            &format!("{qkv}_reshaped"),
            [format!("{qkv}_gemm"), "shape.heads"],
            []
        );
        raw!(
            "Transpose",
            &format!("{qkv}_heads"),
            [format!("{qkv}_reshaped")],
            [Attribute::ints("perm", vec![0, 2, 1, 3])]
        );
    }
    raw!(
        "Transpose",
        "key_t",
        ["key_heads"],
        [Attribute::ints("perm", vec![0, 1, 3, 2])]
    );
    raw!("MatMul", "scores", ["query_heads", "key_t"], []);
    raw!("Div", "scaled_scores", ["scores", "scale"], []);
    raw!("Unsqueeze", "mask_1", ["token_mask", "axis.1"], []);
    raw!("Unsqueeze", "mask_2", ["mask_1", "axis.1"], []);
    raw!("Sub", "mask_inv", ["one", "mask_2"], []);
    raw!("Mul", "mask_bias", ["mask_inv", "neg_inf"], []);
    raw!("Add", "masked_scores", ["scaled_scores", "mask_bias"], []);
    raw!(
        "Softmax",
        "probabilities",
        ["masked_scores"],
        [Attribute::int("axis", -1)]
    );
    raw!(
        "MatMul",
        "context_heads",
        ["probabilities", "value_heads"],
        []
    );
    raw!(
        "Transpose",
        "context",
        ["context_heads"],
        [Attribute::ints("perm", vec![0, 2, 1, 3])]
    );
    raw!("Reshape", "context_flat", ["context", "shape.hidden"], []);
    raw!(
        "Transpose",
        "attention_output_weight_t",
        [format!("{p}.attention.output.weight")],
        [Attribute::ints("perm", vec![1, 0])]
    );
    raw!(
        "MatMul",
        "attention_output_matmul",
        ["context_flat", "attention_output_weight_t"],
        []
    );
    raw!(
        "Add",
        "attention_out",
        [
            "attention_output_matmul",
            format!("{p}.attention.output.bias")
        ],
        []
    );
    raw!(
        "Reshape",
        "attention",
        ["attention_out", "shape.hidden"],
        []
    );
    raw!("Add", "attention_residual", ["hidden", "attention"], []);
    raw!(
        "LayerNormalization",
        "ff_norm",
        [
            "attention_residual",
            format!("{p}.ff_norm.weight"),
            format!("{p}.ff_norm.bias")
        ],
        [
            Attribute::int("axis", -1),
            Attribute::float("epsilon", 1e-5)
        ]
    );
    raw!(
        "Transpose",
        "ff_in_weight_t",
        [format!("{p}.ff_in.weight")],
        [Attribute::ints("perm", vec![1, 0])]
    );
    raw!("MatMul", "ff_in_matmul", ["ff_norm", "ff_in_weight_t"], []);
    raw!(
        "Add",
        "ff_in",
        ["ff_in_matmul", format!("{p}.ff_in.bias")],
        []
    );
    raw!("Relu", "ff_relu", ["ff_in"], []);
    raw!(
        "Transpose",
        "ff_out_weight_t",
        [format!("{p}.ff_out.weight")],
        [Attribute::ints("perm", vec![1, 0])]
    );
    raw!(
        "MatMul",
        "ff_out_matmul",
        ["ff_relu", "ff_out_weight_t"],
        []
    );
    raw!(
        "Add",
        "ff_out",
        ["ff_out_matmul", format!("{p}.ff_out.bias")],
        []
    );
    raw!("Identity", "ff", ["ff_out"], []);
    raw!("Add", "residual", ["attention_residual", "ff"], []);
    raw!("Unsqueeze", "mask_expanded", ["token_mask", "axis.2"], []);
    raw!("Mul", "masked", ["residual", "mask_expanded"], []);
    for name in [
        "attention",
        "attention_residual",
        "ff",
        "residual",
        "masked",
    ] {
        graph.add_value_info(Value::new(
            name,
            TensorElementType::Float32,
            Shape::from_dims([Dim::from("batch"), Dim::from("sequence"), Dim::from(d)]),
        ));
    }
    graph.add_output(Value::new(
        "masked",
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch"), Dim::from("sequence"), Dim::from(d)]),
    ));
    Ok(graph)
}

