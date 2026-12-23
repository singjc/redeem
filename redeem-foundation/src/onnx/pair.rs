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
use super::{chemistry::*, composed::*, context::*, forward::*, heads::*, lowering::*, tensor_table::*, transformer::*};

pub(crate) fn build_foundation_pair_interaction_graph_at(
    metadata: &FoundationCheckpointMetadata,
    tensors: &FoundationTensorTable,
    index: usize,
) -> redeem_onnx::Result<OnnxGraph> {
    let model_dim = metadata.model.peptide.model_dim;
    let tokens = metadata.model.peptide.max_sequence_len + 4;
    let heads = metadata.model.peptide.num_attention_heads;
    let head_dim = model_dim / heads;
    let pair_ff_dim = metadata.model.peptide.pair_ff_dim();
    let residue_ff_dim = metadata.model.peptide.transformer_ff_dim;
    let pair_dim = metadata.model.peptide.pair_dim();
    let mut names = vec![
        (
            format!("interaction.{index}.residue_attention_norm.weight"),
            vec![model_dim],
        ),
        (
            format!("interaction.{index}.residue_attention_norm.bias"),
            vec![model_dim],
        ),
        (
            format!("interaction.{index}.pair_attention_norm.weight"),
            vec![pair_dim],
        ),
        (
            format!("interaction.{index}.pair_attention_norm.bias"),
            vec![pair_dim],
        ),
        (
            format!("interaction.{index}.attention.query.weight"),
            vec![model_dim, model_dim],
        ),
        (
            format!("interaction.{index}.attention.key.weight"),
            vec![model_dim, model_dim],
        ),
        (
            format!("interaction.{index}.attention.value.weight"),
            vec![model_dim, model_dim],
        ),
        (
            format!("interaction.{index}.attention.output.weight"),
            vec![model_dim, model_dim],
        ),
        (
            format!("interaction.{index}.attention.output.bias"),
            vec![model_dim],
        ),
        (
            format!("interaction.{index}.residue_to_pair_norm.weight"),
            vec![model_dim],
        ),
        (
            format!("interaction.{index}.residue_to_pair_norm.bias"),
            vec![model_dim],
        ),
        (
            format!("interaction.{index}.pair_update_left.weight"),
            vec![pair_dim, model_dim],
        ),
        (
            format!("interaction.{index}.pair_update_left.bias"),
            vec![pair_dim],
        ),
        (
            format!("interaction.{index}.pair_update_right.weight"),
            vec![pair_dim, model_dim],
        ),
        (
            format!("interaction.{index}.pair_update_right.bias"),
            vec![pair_dim],
        ),
        (
            format!("interaction.{index}.pair_update_out.weight"),
            vec![pair_dim, pair_dim],
        ),
        (
            format!("interaction.{index}.pair_update_out.bias"),
            vec![pair_dim],
        ),
        (
            format!("interaction.{index}.pair_transition_norm.weight"),
            vec![pair_dim],
        ),
        (
            format!("interaction.{index}.pair_transition_norm.bias"),
            vec![pair_dim],
        ),
        (
            format!("interaction.{index}.pair_transition_in.weight"),
            vec![pair_ff_dim, pair_dim],
        ),
        (
            format!("interaction.{index}.pair_transition_in.bias"),
            vec![pair_ff_dim],
        ),
        (
            format!("interaction.{index}.pair_transition_out.weight"),
            vec![pair_dim, pair_ff_dim],
        ),
        (
            format!("interaction.{index}.pair_transition_out.bias"),
            vec![pair_dim],
        ),
        (
            format!("interaction.{index}.residue_transition_norm.weight"),
            vec![model_dim],
        ),
        (
            format!("interaction.{index}.residue_transition_norm.bias"),
            vec![model_dim],
        ),
        (
            format!("interaction.{index}.residue_transition_in.weight"),
            vec![residue_ff_dim, model_dim],
        ),
        (
            format!("interaction.{index}.residue_transition_in.bias"),
            vec![residue_ff_dim],
        ),
        (
            format!("interaction.{index}.residue_transition_out.weight"),
            vec![model_dim, residue_ff_dim],
        ),
        (
            format!("interaction.{index}.residue_transition_out.bias"),
            vec![model_dim],
        ),
    ];
    names.extend((0..heads).map(|head| {
        (
            format!("interaction.{index}.attention.pair_bias.{head}.weight"),
            vec![1, pair_dim],
        )
    }));
    let mut graph = OnnxGraph::new(&format!("redeem_foundation_pair_interaction_{index}"));
    let hidden = graph.add_input(
        "residue_hidden",
        TensorElementType::Float32,
        Shape::from_dims([
            Dim::from("batch"),
            Dim::from("tokens"),
            Dim::from(model_dim),
        ]),
    );
    let pair = graph.add_input(
        "pair_state",
        TensorElementType::Float32,
        Shape::from_dims([
            Dim::from("batch"),
            Dim::from("tokens"),
            Dim::from("tokens"),
            Dim::from(pair_dim),
        ]),
    );
    let token_mask = graph.add_input(
        "token_mask",
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch"), Dim::from("tokens")]),
    );
    let pair_mask = graph.add_input(
        "pair_mask",
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch"), Dim::from("tokens"), Dim::from("tokens")]),
    );
    for (name, expected) in names {
        let init = tensors
            .initializer(name.as_str(), name.as_str())
            .map_err(|e| redeem_onnx::Error::InvalidGraph(e.to_string()))?;
        let expected_i64 = expected.iter().map(|&v| v as i64).collect::<Vec<_>>();
        if init.dims != expected_i64 {
            return Err(redeem_onnx::Error::InvalidGraph(format!(
                "{name} has shape {:?}, expected {expected:?}",
                init.dims
            )));
        }
        graph.add_initializer(init);
    }
    for (name, values) in [
        ("shape.hidden.flat", vec![-1, model_dim as i64]),
        ("shape.query.flat", vec![-1, model_dim as i64]),
        ("shape.key.flat", vec![-1, model_dim as i64]),
        ("shape.value.flat", vec![-1, model_dim as i64]),
        ("shape.pair.flat", vec![-1, pair_dim as i64]),
        ("shape.context.flat", vec![-1, model_dim as i64]),
    ] {
        graph.add_initializer(
            TensorData::from_i64(name, &[values.len() as i64], &values)
                .map_err(|e| redeem_onnx::Error::InvalidGraph(e.to_string()))?,
        );
    }
    for (name, value) in [
        ("shape.runtime.batch_index", 0i64),
        ("shape.runtime.token_index", 1i64),
        ("shape.runtime.unsqueeze_axes", 0i64),
    ] {
        graph.add_initializer(
            TensorData::from_i64(name, &[], &[value])
                .map_err(|e| redeem_onnx::Error::InvalidGraph(e.to_string()))?,
        );
    }
    add_raw_node(
        &mut graph,
        "Shape",
        "shape.runtime.hidden",
        vec!["residue_hidden".into()],
        vec![],
    );
    add_raw_node(
        &mut graph,
        "Shape",
        "shape.runtime.pair",
        vec!["pair_state".into()],
        vec![],
    );
    for (name, source, index) in [
        (
            "shape.runtime.batch",
            "shape.runtime.hidden",
            "shape.runtime.batch_index",
        ),
        (
            "shape.runtime.token",
            "shape.runtime.hidden",
            "shape.runtime.token_index",
        ),
    ] {
        add_raw_node(
            &mut graph,
            "Gather",
            name,
            vec![source.into(), index.into()],
            vec![Attribute::int("axis", 0)],
        );
        add_raw_node(
            &mut graph,
            "Unsqueeze",
            &format!("{name}_vec"),
            vec![name.into(), "shape.runtime.unsqueeze_axes".into()],
            vec![],
        );
    }
    graph.add_initializer(
        TensorData::from_i64("shape.runtime.model_dim", &[1], &[model_dim as i64])
            .map_err(|e| redeem_onnx::Error::InvalidGraph(e.to_string()))?,
    );
    graph.add_initializer(
        TensorData::from_i64("shape.runtime.pair_dim", &[1], &[pair_dim as i64])
            .map_err(|e| redeem_onnx::Error::InvalidGraph(e.to_string()))?,
    );
    add_raw_node(
        &mut graph,
        "Concat",
        "shape.hidden",
        vec![
            "shape.runtime.batch_vec".into(),
            "shape.runtime.token_vec".into(),
            "shape.runtime.model_dim".into(),
        ],
        vec![Attribute::int("axis", 0)],
    );
    add_raw_node(
        &mut graph,
        "Concat",
        "shape.pair",
        vec![
            "shape.runtime.batch_vec".into(),
            "shape.runtime.token_vec".into(),
            "shape.runtime.token_vec".into(),
            "shape.runtime.pair_dim".into(),
        ],
        vec![Attribute::int("axis", 0)],
    );
    add_raw_node(
        &mut graph,
        "Concat",
        "shape.pair.rows",
        vec![
            "shape.runtime.batch_vec".into(),
            "shape.runtime.token_vec".into(),
            "shape.runtime.pair_dim".into(),
        ],
        vec![Attribute::int("axis", 0)],
    );
    for (name, value) in [
        ("shape.pair.bias.batch_index", 0i64),
        ("shape.pair.bias.token_index", 1i64),
    ] {
        graph.add_initializer(
            TensorData::from_i64(name, &[], &[value])
                .map_err(|e| redeem_onnx::Error::InvalidGraph(e.to_string()))?,
        );
    }
    graph.add_initializer(
        TensorData::from_i64("shape.pair.bias.unsqueeze_axes", &[1], &[0])
            .map_err(|e| redeem_onnx::Error::InvalidGraph(e.to_string()))?,
    );
    add_raw_node(
        &mut graph,
        "Shape",
        "shape.pair.input_shape",
        vec!["pair_state".into()],
        vec![],
    );
    for (name, index) in [
        ("shape.pair.bias.batch", "shape.pair.bias.batch_index"),
        ("shape.pair.bias.token", "shape.pair.bias.token_index"),
    ] {
        add_raw_node(
            &mut graph,
            "Gather",
            name,
            vec!["shape.pair.input_shape".into(), index.into()],
            vec![Attribute::int("axis", 0)],
        );
        add_raw_node(
            &mut graph,
            "Unsqueeze",
            &format!("{name}_vec"),
            vec![name.into(), "shape.pair.bias.unsqueeze_axes".into()],
            vec![],
        );
    }
    add_raw_node(
        &mut graph,
        "Concat",
        "shape.pair.bias",
        vec![
            "shape.pair.bias.batch_vec".into(),
            "shape.pair.bias.token_vec".into(),
            "shape.pair.bias.token_vec".into(),
        ],
        vec![Attribute::int("axis", 0)],
    );
    graph.add_initializer(
        TensorData::from_i64("shape.attention.batch", &[1], &[-1])
            .map_err(|e| redeem_onnx::Error::InvalidGraph(e.to_string()))?,
    );
    graph.add_initializer(
        TensorData::from_i64(
            "shape.attention.tail",
            &[2],
            &[heads as i64, head_dim as i64],
        )
        .map_err(|e| redeem_onnx::Error::InvalidGraph(e.to_string()))?,
    );
    add_raw_node(
        &mut graph,
        "Shape",
        "shape.attention.hidden",
        vec!["residue_hidden".into()],
        vec![],
    );
    graph.add_initializer(
        TensorData::from_i64("shape.attention.token_index", &[], &[1])
            .map_err(|e| redeem_onnx::Error::InvalidGraph(e.to_string()))?,
    );
    add_raw_node(
        &mut graph,
        "Gather",
        "shape.attention.token_scalar",
        vec![
            "shape.attention.hidden".into(),
            "shape.attention.token_index".into(),
        ],
        vec![Attribute::int("axis", 0)],
    );
    graph.add_initializer(
        TensorData::from_i64("shape.attention.unsqueeze_axes", &[1], &[0])
            .map_err(|e| redeem_onnx::Error::InvalidGraph(e.to_string()))?,
    );
    add_raw_node(
        &mut graph,
        "Unsqueeze",
        "shape.attention.token",
        vec![
            "shape.attention.token_scalar".into(),
            "shape.attention.unsqueeze_axes".into(),
        ],
        vec![],
    );
    add_raw_node(
        &mut graph,
        "Concat",
        "shape.query",
        vec![
            "shape.attention.batch".into(),
            "shape.attention.token".into(),
            "shape.attention.tail".into(),
        ],
        vec![Attribute::int("axis", 0)],
    );
    add_raw_node(
        &mut graph,
        "Identity",
        "shape.key",
        vec!["shape.query".into()],
        vec![],
    );
    add_raw_node(
        &mut graph,
        "Identity",
        "shape.value",
        vec!["shape.query".into()],
        vec![],
    );
    for (name, value) in [
        ("attention_scale", (head_dim as f32).sqrt()),
        ("mask.one", 1.0),
        ("mask.neg_inf", -10_000.0),
    ] {
        graph.add_initializer(
            TensorData::from_f32(name, &[], &[value])
                .map_err(|e| redeem_onnx::Error::InvalidGraph(e.to_string()))?,
        );
    }
    for (name, axes) in [
        ("axes.unsqueeze.1", vec![1]),
        ("axes.unsqueeze.2", vec![2]),
        ("axes.unsqueeze.3", vec![3]),
    ] {
        graph.add_initializer(
            TensorData::from_i64(name, &[1], &axes)
                .map_err(|e| redeem_onnx::Error::InvalidGraph(e.to_string()))?,
        );
    }
    // The exporter crate exposes the required standard ONNX operations, but its helpers borrow the graph
    // mutably for each call. Assemble this focused contract with raw nodes to keep every Gemm explicitly
    // rank-2 via flatten/reshape boundaries.
    macro_rules! add {
        ($op:expr, $name:expr, $inputs:expr $(,)?) => {
            add_raw_node(&mut graph, $op, $name, $inputs, Vec::new());
        };
    }
    add_raw_node(
        &mut graph,
        "LayerNormalization",
        "residue_attention_norm",
        vec![
            "residue_hidden".into(),
            format!("interaction.{index}.residue_attention_norm.weight").into(),
            format!("interaction.{index}.residue_attention_norm.bias").into(),
        ],
        vec![
            Attribute::int("axis", -1),
            Attribute::float("epsilon", 1e-5),
        ],
    );
    add_raw_node(
        &mut graph,
        "LayerNormalization",
        "pair_attention_norm",
        vec![
            "pair_state".into(),
            format!("interaction.{index}.pair_attention_norm.weight").into(),
            format!("interaction.{index}.pair_attention_norm.bias").into(),
        ],
        vec![
            Attribute::int("axis", -1),
            Attribute::float("epsilon", 1e-5),
        ],
    );
    for (prefix, weight) in [("query", "query"), ("key", "key"), ("value", "value")] {
        add!(
            "Reshape",
            &format!("{prefix}_flat"),
            vec![
                "residue_attention_norm".into(),
                format!("shape.{prefix}.flat"),
            ],
        );
        add_raw_node(
            &mut graph,
            "Gemm",
            &format!("{prefix}_gemm"),
            vec![
                format!("{prefix}_flat"),
                format!("interaction.{index}.attention.{weight}.weight"),
            ],
            vec![Attribute::int("transB", 1)],
        );
        add!(
            "Reshape",
            &format!("{prefix}_reshaped"),
            vec![format!("{prefix}_gemm"), format!("shape.{prefix}")],
        );
        add_raw_node(
            &mut graph,
            "Transpose",
            &format!("{prefix}_heads"),
            vec![format!("{prefix}_reshaped")],
            vec![Attribute::ints("perm", vec![0, 2, 1, 3])],
        );
    }
    add_raw_node(
        &mut graph,
        "Transpose",
        "key_heads_transposed",
        vec!["key_heads".into()],
        vec![Attribute::ints("perm", vec![0, 1, 3, 2])],
    );
    add!(
        "MatMul",
        "attention_logits",
        vec!["query_heads".into(), "key_heads_transposed".into()],
    );
    add!(
        "Div",
        "scaled_attention_logits",
        vec!["attention_logits".into(), "attention_scale".into()],
    );
    for head in 0..heads {
        add!(
            "Reshape",
            &format!("pair_bias_{head}_flat"),
            vec!["pair_attention_norm".into(), "shape.pair.flat".into()],
        );
        add_raw_node(
            &mut graph,
            "Gemm",
            &format!("pair_bias_{head}_gemm"),
            vec![
                format!("pair_bias_{head}_flat"),
                format!("interaction.{index}.attention.pair_bias.{head}.weight"),
            ],
            vec![Attribute::int("transB", 1)],
        );
        add!(
            "Reshape",
            &format!("pair_bias_{head}"),
            vec![format!("pair_bias_{head}_gemm"), "shape.pair.bias".into()],
        );
        add_raw_node(
            &mut graph,
            "Unsqueeze",
            &format!("pair_bias_{head}_head"),
            vec![format!("pair_bias_{head}"), "axes.unsqueeze.1".into()],
            Vec::new(),
        );
    }
    add_raw_node(
        &mut graph,
        "Concat",
        "pair_bias_heads",
        (0..heads).map(|h| format!("pair_bias_{h}_head")).collect(),
        vec![Attribute::int("axis", 1)],
    );
    add!(
        "Add",
        "pair_conditioned_logits",
        vec!["scaled_attention_logits".into(), "pair_bias_heads".into()],
    );
    add!(
        "Unsqueeze",
        "key_mask_1",
        vec!["token_mask".into(), "axes.unsqueeze.1".into()],
    );
    add!(
        "Unsqueeze",
        "key_mask",
        vec!["key_mask_1".into(), "axes.unsqueeze.1".into()],
    );
    add!(
        "Sub",
        "key_mask_inverted",
        vec!["mask.one".into(), "key_mask".into()],
    );
    add!(
        "Mul",
        "key_mask_bias",
        vec!["key_mask_inverted".into(), "mask.neg_inf".into()],
    );
    if metadata.model.peptide.charge_invariant_rt {
        // Same constant bias as the native `context_isolation_bias`: non-context queries may
        // not attend to the CCS/MS2 task keys, so RT stays precursor-context free.
        graph.add_initializer(
            TensorData::from_f32(
                "context_isolation_bias",
                &[tokens as i64, tokens as i64],
                &crate::pair_encoder::context_isolation_bias_values(tokens),
            )
            .map_err(|e| redeem_onnx::Error::InvalidGraph(e.to_string()))?,
        );
        // The token axis is dynamic: crop the max-length bias to the runtime [tokens, tokens].
        // Task tokens come first, so the top-left block is the bias for any shorter batch.
        for (name, values) in [
            ("context_isolation_bias.starts", [0i64, 0]),
            ("context_isolation_bias.axes", [0i64, 1]),
        ] {
            graph.add_initializer(
                TensorData::from_i64(name, &[2], &values)
                    .map_err(|e| redeem_onnx::Error::InvalidGraph(e.to_string()))?,
            );
        }
        add_raw_node(
            &mut graph,
            "Concat",
            "context_isolation_bias.ends",
            vec![
                "shape.runtime.token_vec".into(),
                "shape.runtime.token_vec".into(),
            ],
            vec![Attribute::int("axis", 0)],
        );
        add!(
            "Slice",
            "context_isolation_bias_runtime",
            vec![
                "context_isolation_bias".into(),
                "context_isolation_bias.starts".into(),
                "context_isolation_bias.ends".into(),
                "context_isolation_bias.axes".into(),
            ],
        );
        add!(
            "Add",
            "key_masked_attention_logits",
            vec!["pair_conditioned_logits".into(), "key_mask_bias".into()],
        );
        add!(
            "Add",
            "masked_attention_logits",
            vec![
                "key_masked_attention_logits".into(),
                "context_isolation_bias_runtime".into(),
            ],
        );
    } else {
        add!(
            "Add",
            "masked_attention_logits",
            vec!["pair_conditioned_logits".into(), "key_mask_bias".into()],
        );
    }
    add_raw_node(
        &mut graph,
        "Softmax",
        "attention_probabilities",
        vec!["masked_attention_logits".into()],
        vec![Attribute::int("axis", -1)],
    );
    add!(
        "MatMul",
        "attention_context_heads",
        vec!["attention_probabilities".into(), "value_heads".into()],
    );
    add_raw_node(
        &mut graph,
        "Transpose",
        "attention_context_tokens",
        vec!["attention_context_heads".into()],
        vec![Attribute::ints("perm", vec![0, 2, 1, 3])],
    );
    add!(
        "Reshape",
        "attention_context_flat",
        vec![
            "attention_context_tokens".into(),
            "shape.context.flat".into(),
        ],
    );
    add_raw_node(
        &mut graph,
        "Gemm",
        "attention_output_gemm",
        vec![
            "attention_context_flat".into(),
            format!("interaction.{index}.attention.output.weight").into(),
            format!("interaction.{index}.attention.output.bias").into(),
        ],
        vec![Attribute::int("transB", 1)],
    );
    add!(
        "Reshape",
        "attention_output",
        vec!["attention_output_gemm".into(), "shape.hidden".into()],
    );
    add!(
        "Unsqueeze",
        "token_mask_expanded",
        vec!["token_mask".into(), "axes.unsqueeze.2".into()],
    );
    add!(
        "Unsqueeze",
        "token_mask_expanded_2",
        vec!["token_mask".into(), "axes.unsqueeze.2".into()],
    );
    add!(
        "Unsqueeze",
        "pair_mask_expanded",
        vec!["pair_mask".into(), "axes.unsqueeze.3".into()],
    );
    add!(
        "Unsqueeze",
        "pair_mask_expanded_2",
        vec!["pair_mask".into(), "axes.unsqueeze.3".into()],
    );
    add!(
        "Add",
        "attention_residual",
        vec!["residue_hidden".into(), "attention_output".into()],
    );
    add!(
        "Mul",
        "attention_masked",
        vec!["attention_residual".into(), "token_mask_expanded".into()],
    );
    for (norm, input) in [
        ("residue_to_pair_norm", "attention_masked"),
        ("residue_transition_norm", "attention_masked"),
    ] {
        add_raw_node(
            &mut graph,
            "LayerNormalization",
            norm,
            vec![
                input.into(),
                format!("interaction.{index}.{norm}.weight"),
                format!("interaction.{index}.{norm}.bias"),
            ],
            vec![
                Attribute::int("axis", -1),
                Attribute::float("epsilon", 1e-5),
            ],
        );
    }
    for side in ["left", "right"] {
        add!(
            "Reshape",
            &format!("pair_update_{side}_flat"),
            vec!["residue_to_pair_norm".into(), "shape.hidden.flat".into()],
        );
        add_raw_node(
            &mut graph,
            "Gemm",
            &format!("pair_update_{side}_gemm"),
            vec![
                format!("pair_update_{side}_flat"),
                format!("interaction.{index}.pair_update_{side}.weight"),
                format!("interaction.{index}.pair_update_{side}.bias"),
            ],
            vec![Attribute::int("transB", 1)],
        );
        add!(
            "Reshape",
            &format!("pair_update_{side}_rows"),
            vec![format!("pair_update_{side}_gemm"), "shape.pair.rows".into()],
        );
        add!(
            "Unsqueeze",
            &format!("pair_update_{side}"),
            vec![
                format!("pair_update_{side}_rows"),
                if side == "left" {
                    "axes.unsqueeze.2".into()
                } else {
                    "axes.unsqueeze.1".into()
                },
            ],
        );
    }
    add!(
        "Add",
        "pair_update_sum",
        vec!["pair_update_left".into(), "pair_update_right".into()],
    );
    add!(
        "Mul",
        "pair_update_product",
        vec!["pair_update_left".into(), "pair_update_right".into()],
    );
    add!(
        "Add",
        "pair_update_combined",
        vec!["pair_update_sum".into(), "pair_update_product".into()],
    );
    add!(
        "Relu",
        "pair_update_relu",
        vec!["pair_update_combined".into()],
    );
    add!(
        "Reshape",
        "pair_update_out_flat",
        vec!["pair_update_relu".into(), "shape.pair.flat".into()],
    );
    add_raw_node(
        &mut graph,
        "Gemm",
        "pair_update_out_gemm",
        vec![
            "pair_update_out_flat".into(),
            format!("interaction.{index}.pair_update_out.weight").into(),
            format!("interaction.{index}.pair_update_out.bias").into(),
        ],
        vec![Attribute::int("transB", 1)],
    );
    add!(
        "Reshape",
        "pair_update",
        vec!["pair_update_out_gemm".into(), "shape.pair".into()],
    );
    add!(
        "Add",
        "pair_update_residual",
        vec!["pair_state".into(), "pair_update".into()],
    );
    add!(
        "Mul",
        "pair_update_masked",
        vec!["pair_update_residual".into(), "pair_mask_expanded".into()],
    );
    add_raw_node(
        &mut graph,
        "LayerNormalization",
        "pair_transition_norm",
        vec![
            "pair_update_masked".into(),
            format!("interaction.{index}.pair_transition_norm.weight"),
            format!("interaction.{index}.pair_transition_norm.bias"),
        ],
        vec![
            Attribute::int("axis", -1),
            Attribute::float("epsilon", 1e-5),
        ],
    );
    add!(
        "Reshape",
        "pair_transition_flat",
        vec!["pair_transition_norm".into(), "shape.pair.flat".into()],
    );
    add_raw_node(
        &mut graph,
        "Gemm",
        "pair_transition_in",
        vec![
            "pair_transition_flat".into(),
            format!("interaction.{index}.pair_transition_in.weight").into(),
            format!("interaction.{index}.pair_transition_in.bias").into(),
        ],
        vec![Attribute::int("transB", 1)],
    );
    add!(
        "Relu",
        "pair_transition_relu",
        vec!["pair_transition_in".into()],
    );
    add_raw_node(
        &mut graph,
        "Gemm",
        "pair_transition_out",
        vec![
            "pair_transition_relu".into(),
            format!("interaction.{index}.pair_transition_out.weight").into(),
            format!("interaction.{index}.pair_transition_out.bias").into(),
        ],
        vec![Attribute::int("transB", 1)],
    );
    add!(
        "Reshape",
        "pair_transition_out_reshaped",
        vec!["pair_transition_out".into(), "shape.pair".into()],
    );
    add!(
        "Add",
        "pair_transition_residual",
        vec![
            "pair_update_masked".into(),
            "pair_transition_out_reshaped".into(),
        ],
    );
    add!(
        "Mul",
        "pair_transition_masked",
        vec![
            "pair_transition_residual".into(),
            "pair_mask_expanded_2".into(),
        ],
    );
    add!(
        "Reshape",
        "residue_transition_flat",
        vec!["residue_transition_norm".into(), "shape.hidden.flat".into()],
    );
    add_raw_node(
        &mut graph,
        "Gemm",
        "residue_transition_in",
        vec![
            "residue_transition_flat".into(),
            format!("interaction.{index}.residue_transition_in.weight").into(),
            format!("interaction.{index}.residue_transition_in.bias").into(),
        ],
        vec![Attribute::int("transB", 1)],
    );
    add!(
        "Relu",
        "residue_transition_relu",
        vec!["residue_transition_in".into()],
    );
    add_raw_node(
        &mut graph,
        "Gemm",
        "residue_transition_out",
        vec![
            "residue_transition_relu".into(),
            format!("interaction.{index}.residue_transition_out.weight").into(),
            format!("interaction.{index}.residue_transition_out.bias").into(),
        ],
        vec![Attribute::int("transB", 1)],
    );
    add!(
        "Reshape",
        "residue_transition_out_reshaped",
        vec!["residue_transition_out".into(), "shape.hidden".into()],
    );
    add!(
        "Add",
        "residue_transition_residual",
        vec![
            "attention_masked".into(),
            "residue_transition_out_reshaped".into(),
        ],
    );
    add!(
        "Mul",
        "residue_transition_masked",
        vec![
            "residue_transition_residual".into(),
            "token_mask_expanded_2".into(),
        ],
    );
    graph.add_output(Value::new(
        "residue_transition_masked",
        TensorElementType::Float32,
        Shape::from_dims([
            Dim::from("batch"),
            Dim::from("tokens"),
            Dim::from(model_dim),
        ]),
    ));
    graph.add_output(Value::new(
        "pair_transition_masked",
        TensorElementType::Float32,
        Shape::from_dims([
            Dim::from("batch"),
            Dim::from("tokens"),
            Dim::from("tokens"),
            Dim::from(pair_dim),
        ]),
    ));
    Ok(graph)
}

/// Build the native final residue-state normalization and token-mask slice.
///
/// The normalization parameters are required from the checkpoint under their native tensor
/// names. No fallback or placeholder weights are accepted by this numerical export.

pub fn build_foundation_pair_initialization_graph(
    metadata: &FoundationCheckpointMetadata,
    tensors: &FoundationTensorTable,
) -> redeem_onnx::Result<OnnxGraph> {
    let sequence = metadata.model.peptide.max_sequence_len;
    let tokens = sequence + 4;
    let model_dim = metadata.model.peptide.model_dim;
    let atom_features = metadata.model.peptide.atom_feature_dim;
    let pair_dim = metadata.model.peptide.pair_dim();
    let names = [
        ("pair.init_left.weight", vec![pair_dim, model_dim]),
        ("pair.init_left.bias", vec![pair_dim]),
        ("pair.init_right.weight", vec![pair_dim, model_dim]),
        ("pair.init_right.bias", vec![pair_dim]),
        ("pair.chemistry_left.weight", vec![pair_dim, atom_features]),
        ("pair.chemistry_left.bias", vec![pair_dim]),
        ("pair.chemistry_right.weight", vec![pair_dim, atom_features]),
        ("pair.chemistry_right.bias", vec![pair_dim]),
        ("pair.relative_projection.weight", vec![pair_dim, 6]),
        ("pair.relative_projection.bias", vec![pair_dim]),
        ("pair.input_norm.weight", vec![pair_dim]),
        ("pair.input_norm.bias", vec![pair_dim]),
    ];
    let mut graph = OnnxGraph::new("redeem_foundation_pair_initialization");
    let task_tokens = graph.add_input(
        "contextual_task_tokens",
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch"), Dim::from(4usize), Dim::from(model_dim)]),
    );
    let residue_embeddings = graph.add_input(
        "residue_embeddings",
        TensorElementType::Float32,
        Shape::from_dims([
            Dim::from("batch"),
            Dim::from("sequence"),
            Dim::from(model_dim),
        ]),
    );
    let hidden = ops::concat(
        &mut graph,
        &[task_tokens, residue_embeddings],
        1,
        "pair_hidden",
    )?;
    graph.add_initializer(
        TensorData::from_i64("pair_rows.batch", &[1], &[-1])
            .map_err(|e| redeem_onnx::Error::InvalidGraph(e.to_string()))?,
    );
    graph.add_initializer(
        TensorData::from_i64("pair_rows.tail", &[1], &[pair_dim as i64])
            .map_err(|e| redeem_onnx::Error::InvalidGraph(e.to_string()))?,
    );
    graph.add_initializer(
        TensorData::from_i64("pair_rows.token_index", &[], &[1])
            .map_err(|e| redeem_onnx::Error::InvalidGraph(e.to_string()))?,
    );
    graph.add_initializer(
        TensorData::from_i64("pair_rows.unsqueeze_axes", &[1], &[0])
            .map_err(|e| redeem_onnx::Error::InvalidGraph(e.to_string()))?,
    );
    add_raw_node(
        &mut graph,
        "Shape",
        "pair_rows.hidden_shape",
        vec![hidden.name.clone()],
        vec![],
    );
    add_raw_node(
        &mut graph,
        "Gather",
        "pair_rows.token_scalar",
        vec![
            "pair_rows.hidden_shape".into(),
            "pair_rows.token_index".into(),
        ],
        vec![Attribute::int("axis", 0)],
    );
    add_raw_node(
        &mut graph,
        "Unsqueeze",
        "pair_rows.token",
        vec![
            "pair_rows.token_scalar".into(),
            "pair_rows.unsqueeze_axes".into(),
        ],
        vec![],
    );
    add_raw_node(
        &mut graph,
        "Concat",
        "pair_rows.shape",
        vec![
            "pair_rows.batch".into(),
            "pair_rows.token".into(),
            "pair_rows.tail".into(),
        ],
        vec![Attribute::int("axis", 0)],
    );
    let chemistry = graph.add_input(
        "relative_pair_chemistry",
        TensorElementType::Float32,
        Shape::from_dims([
            Dim::from("batch"),
            Dim::from("tokens"),
            Dim::from(atom_features),
        ]),
    );
    let relative = graph.add_input(
        "relative_pair_features",
        TensorElementType::Float32,
        Shape::from_dims([
            Dim::from(1usize),
            Dim::from("tokens"),
            Dim::from("tokens"),
            Dim::from(6usize),
        ]),
    );
    let pair_mask = graph.add_input(
        "pair_mask",
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch"), Dim::from("tokens"), Dim::from("tokens")]),
    );
    for (name, expected) in names {
        let initializer = tensors
            .initializer(name, name)
            .map_err(|error| redeem_onnx::Error::InvalidGraph(error.to_string()))?;
        if initializer.dims != expected.iter().map(|&dim| dim as i64).collect::<Vec<_>>() {
            return Err(redeem_onnx::Error::InvalidGraph(format!(
                "pair initializer `{name}` has shape {:?}, expected {expected:?}",
                initializer.dims
            )));
        }
        graph.add_initializer(initializer);
    }
    let hidden_flat = ops::reshape_to(
        &mut graph,
        hidden.clone(),
        &[-1, model_dim as i64],
        "pair_hidden_flat",
    )?;
    let left = ops::linear(
        &mut graph,
        hidden_flat.clone(),
        "pair.init_left.weight",
        Some("pair.init_left.bias"),
        "pair_init_left_flat",
    )?;
    add_raw_node(
        &mut graph,
        "Reshape",
        "pair_init_left_rows",
        vec![left.name, "pair_rows.shape".into()],
        vec![],
    );
    let left = Value::new(
        "pair_init_left_rows",
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch"), Dim::from("tokens"), Dim::from(pair_dim)]),
    );
    let left = ops::unsqueeze_axes(&mut graph, left, &[2], "pair_init_left_unsqueezed")?;
    let right = ops::linear(
        &mut graph,
        hidden_flat,
        "pair.init_right.weight",
        Some("pair.init_right.bias"),
        "pair_init_right_flat",
    )?;
    add_raw_node(
        &mut graph,
        "Reshape",
        "pair_init_right_rows",
        vec![right.name, "pair_rows.shape".into()],
        vec![],
    );
    let right = Value::new(
        "pair_init_right_rows",
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch"), Dim::from("tokens"), Dim::from(pair_dim)]),
    );
    let right = ops::unsqueeze_axes(&mut graph, right, &[1], "pair_init_right_unsqueezed")?;
    let chemistry_flat = ops::reshape_to(
        &mut graph,
        chemistry,
        &[-1, atom_features as i64],
        "pair_chemistry_flat",
    )?;
    let chemistry_left = ops::linear(
        &mut graph,
        chemistry_flat.clone(),
        "pair.chemistry_left.weight",
        Some("pair.chemistry_left.bias"),
        "pair_chemistry_left_flat",
    )?;
    add_raw_node(
        &mut graph,
        "Reshape",
        "pair_chemistry_left_rows",
        vec![chemistry_left.name, "pair_rows.shape".into()],
        vec![],
    );
    let chemistry_left = Value::new(
        "pair_chemistry_left_rows",
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch"), Dim::from("tokens"), Dim::from(pair_dim)]),
    );
    let chemistry_right = ops::linear(
        &mut graph,
        chemistry_flat,
        "pair.chemistry_right.weight",
        Some("pair.chemistry_right.bias"),
        "pair_chemistry_right_flat",
    )?;
    add_raw_node(
        &mut graph,
        "Reshape",
        "pair_chemistry_right_rows",
        vec![chemistry_right.name, "pair_rows.shape".into()],
        vec![],
    );
    let chemistry_right = Value::new(
        "pair_chemistry_right_rows",
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch"), Dim::from("tokens"), Dim::from(pair_dim)]),
    );
    // Native initialization projects residue chemistry only, then prepends four zero task rows.
    // Projecting token-aligned zero chemistry would incorrectly retain the projection bias in those
    // task rows and changes the pair state before the first interaction block.
    let pair_zero = graph.add_initializer_value(
        TensorData::from_f32("pair_zero", &[], &[0.0])
            .map_err(|e| redeem_onnx::Error::InvalidGraph(e.to_string()))?,
    );
    let chemistry_left_task = ops::slice_i64(
        &mut graph,
        chemistry_left.clone(),
        &[0],
        &[4],
        Some(&[1]),
        Some(&[1]),
        "pair_chemistry_left_task_rows",
    )?;
    let chemistry_left_task = ops::mul(
        &mut graph,
        chemistry_left_task,
        pair_zero.clone(),
        "pair_chemistry_left_zero_task_rows",
    )?;
    let chemistry_left_residue = ops::slice_i64(
        &mut graph,
        chemistry_left,
        &[4],
        &[tokens as i64],
        Some(&[1]),
        Some(&[1]),
        "pair_chemistry_left_residue_rows",
    )?;
    let chemistry_left = ops::concat(
        &mut graph,
        &[chemistry_left_task, chemistry_left_residue],
        1,
        "pair_chemistry_left_rows_native",
    )?;
    let chemistry_right_task = ops::slice_i64(
        &mut graph,
        chemistry_right.clone(),
        &[0],
        &[4],
        Some(&[1]),
        Some(&[1]),
        "pair_chemistry_right_task_rows",
    )?;
    let chemistry_right_task = ops::mul(
        &mut graph,
        chemistry_right_task,
        pair_zero,
        "pair_chemistry_right_zero_task_rows",
    )?;
    let chemistry_right_residue = ops::slice_i64(
        &mut graph,
        chemistry_right,
        &[4],
        &[tokens as i64],
        Some(&[1]),
        Some(&[1]),
        "pair_chemistry_right_residue_rows",
    )?;
    let chemistry_right = ops::concat(
        &mut graph,
        &[chemistry_right_task, chemistry_right_residue],
        1,
        "pair_chemistry_right_rows_native",
    )?;
    let chemistry_left = ops::unsqueeze_axes(
        &mut graph,
        chemistry_left,
        &[2],
        "pair_chemistry_left_unsqueezed",
    )?;
    let chemistry_right = ops::unsqueeze_axes(
        &mut graph,
        chemistry_right,
        &[1],
        "pair_chemistry_right_unsqueezed",
    )?;
    let relative = ops::reshape_to(
        &mut graph,
        relative,
        &[-1, 6],
        "relative_pair_features_flat",
    )?;
    let relative = ops::linear(
        &mut graph,
        relative,
        "pair.relative_projection.weight",
        Some("pair.relative_projection.bias"),
        "pair_relative_projection_flat",
    )?;
    graph.add_initializer(
        TensorData::from_i64("pair_shape.token_index", &[], &[1])
            .map_err(|e| redeem_onnx::Error::InvalidGraph(e.to_string()))?,
    );
    graph.add_initializer(
        TensorData::from_i64("pair_shape.unsqueeze_axes", &[1], &[0])
            .map_err(|e| redeem_onnx::Error::InvalidGraph(e.to_string()))?,
    );
    graph.add_initializer(
        TensorData::from_i64("pair_shape.batch", &[1], &[-1])
            .map_err(|e| redeem_onnx::Error::InvalidGraph(e.to_string()))?,
    );
    graph.add_initializer(
        TensorData::from_i64("pair_shape.tail", &[1], &[pair_dim as i64])
            .map_err(|e| redeem_onnx::Error::InvalidGraph(e.to_string()))?,
    );
    add_raw_node(
        &mut graph,
        "Shape",
        "pair_shape.hidden_shape",
        vec![hidden.name.clone()],
        vec![],
    );
    add_raw_node(
        &mut graph,
        "Gather",
        "pair_shape.token_scalar",
        vec![
            "pair_shape.hidden_shape".into(),
            "pair_shape.token_index".into(),
        ],
        vec![Attribute::int("axis", 0)],
    );
    add_raw_node(
        &mut graph,
        "Unsqueeze",
        "pair_shape.token",
        vec![
            "pair_shape.token_scalar".into(),
            "pair_shape.unsqueeze_axes".into(),
        ],
        vec![],
    );
    add_raw_node(
        &mut graph,
        "Concat",
        "pair_shape.tokens",
        vec![
            "pair_shape.batch".into(),
            "pair_shape.token".into(),
            "pair_shape.token".into(),
            "pair_shape.tail".into(),
        ],
        vec![Attribute::int("axis", 0)],
    );
    add_raw_node(
        &mut graph,
        "Reshape",
        "pair_relative_projection",
        vec![relative.name, "pair_shape.tokens".into()],
        vec![],
    );
    let relative = Value::new(
        "pair_relative_projection",
        TensorElementType::Float32,
        Shape::from_dims([
            Dim::from("batch"),
            Dim::from("tokens"),
            Dim::from("tokens"),
            Dim::from(pair_dim),
        ]),
    );
    let pair = ops::add(&mut graph, left, right, "pair_init_sum")?;
    let pair = ops::add(&mut graph, pair, chemistry_left, "pair_chemistry_left_sum")?;
    let pair = ops::add(&mut graph, pair, chemistry_right, "pair_chemistry_sum")?;
    let pair = ops::add(&mut graph, pair, relative, "pair_relative_sum")?;
    let pair = ops::layer_normalization(
        &mut graph,
        pair,
        "pair.input_norm.weight",
        Some("pair.input_norm.bias"),
        -1,
        1e-5,
        "pair_initialized",
    )?;
    let mask = ops::unsqueeze_axes(&mut graph, pair_mask, &[3], "pair_mask_expanded")?;
    let output = ops::mul(&mut graph, pair, mask, "pair_state")?;
    graph.add_output(Value::new(
        output.name,
        TensorElementType::Float32,
        Shape::from_dims([
            Dim::from("batch"),
            Dim::from("tokens"),
            Dim::from("tokens"),
            Dim::from(pair_dim),
        ]),
    ));
    Ok(graph)
}

/// Build the first native residue-pair interaction block numerically in inference mode.
///
/// All parameters are loaded from the checkpoint under `interaction.0.*`; no synthetic weights are
/// accepted. Dropout is intentionally absent because this graph is an inference export.
pub fn build_foundation_pair_interaction_graph(
    metadata: &FoundationCheckpointMetadata,
    tensors: &FoundationTensorTable,
) -> redeem_onnx::Result<OnnxGraph> {
    build_foundation_pair_interaction_graph_at(metadata, tensors, 0)
}

/// Build the second native residue-pair interaction block from `interaction.1.*` tensors.
pub fn build_foundation_pair_interaction_1_graph(
    metadata: &FoundationCheckpointMetadata,
    tensors: &FoundationTensorTable,
) -> redeem_onnx::Result<OnnxGraph> {
    build_foundation_pair_interaction_graph_at(metadata, tensors, 1)
}

/// Compose pair initialization with all native pair interaction blocks.
///
/// The composition keeps the task-plus-residue `pair_hidden` boundary from pair initialization,
/// carries the exact checkpoint initializer names through both interaction fragments, and exposes
/// only the shared masks and source tensors as public inputs.
pub fn build_foundation_pair_interaction_chain_graph(
    metadata: &FoundationCheckpointMetadata,
    tensors: &FoundationTensorTable,
) -> redeem_onnx::Result<OnnxGraph> {
    let layers = metadata.model.peptide.transformer_layers;
    if layers == 0 {
        return Err(redeem_onnx::Error::InvalidGraph(
            "Foundation export requires at least one pair interaction block".into(),
        ));
    }
    let initialization = build_foundation_pair_initialization_graph(metadata, tensors)?;
    let model_dim = metadata.model.peptide.model_dim;
    let tokens = metadata.model.peptide.max_sequence_len + 4;
    let atom_features = metadata.model.peptide.atom_feature_dim;
    let mut graph = OnnxGraph::new("redeem_foundation_pair_interaction_chain");
    for (name, shape) in [
        (
            "contextual_task_tokens",
            Shape::from_dims([Dim::from("batch"), Dim::from(4usize), Dim::from(model_dim)]),
        ),
        (
            "residue_embeddings",
            Shape::from_dims([
                Dim::from("batch"),
                Dim::from("sequence"),
                Dim::from(model_dim),
            ]),
        ),
        (
            "relative_pair_chemistry",
            Shape::from_dims([
                Dim::from("batch"),
                Dim::from("tokens"),
                Dim::from(atom_features),
            ]),
        ),
        (
            "relative_pair_features",
            Shape::from_dims([
                Dim::from(1usize),
                Dim::from("tokens"),
                Dim::from("tokens"),
                Dim::from(6usize),
            ]),
        ),
        (
            "token_mask",
            Shape::from_dims([Dim::from("batch"), Dim::from("tokens")]),
        ),
        (
            "pair_mask",
            Shape::from_dims([Dim::from("batch"), Dim::from("tokens"), Dim::from("tokens")]),
        ),
    ] {
        graph.add_input(name, TensorElementType::Float32, shape);
    }
    compose_fragment(
        &mut graph,
        &initialization,
        "init",
        HashMap::new(),
        HashMap::from([
            ("pair_hidden".to_string(), "pair_hidden".to_string()),
            ("pair_state".to_string(), "pair_state_0".to_string()),
        ]),
    );
    let mut residue_name = "pair_hidden".to_string();
    let mut pair_name = "pair_state_0".to_string();
    for index in 0..layers {
        let interaction = build_foundation_pair_interaction_graph_at(metadata, tensors, index)?;
        let next_residue = if index + 1 == layers {
            "residue_hidden".to_string()
        } else {
            format!("residue_hidden_{}", index + 1)
        };
        let next_pair = if index + 1 == layers {
            "pair_state".to_string()
        } else {
            format!("pair_state_{}", index + 1)
        };
        compose_fragment(
            &mut graph,
            &interaction,
            &format!("interaction_{index}"),
            HashMap::from([
                ("residue_hidden".to_string(), residue_name.clone()),
                ("pair_state".to_string(), pair_name.clone()),
                ("token_mask".to_string(), "token_mask".to_string()),
                ("pair_mask".to_string(), "pair_mask".to_string()),
            ]),
            HashMap::from([
                (
                    "residue_transition_masked".to_string(),
                    next_residue.clone(),
                ),
                ("pair_transition_masked".to_string(), next_pair.clone()),
            ]),
        );
        residue_name = next_residue;
        pair_name = next_pair;
    }
    graph.add_output(Value::new(
        "residue_hidden",
        TensorElementType::Float32,
        Shape::from_dims([
            Dim::from("batch"),
            Dim::from("tokens"),
            Dim::from(model_dim),
        ]),
    ));
    graph.add_output(Value::new(
        "pair_state",
        TensorElementType::Float32,
        Shape::from_dims([
            Dim::from("batch"),
            Dim::from("tokens"),
            Dim::from("tokens"),
            Dim::from(metadata.model.peptide.pair_dim()),
        ]),
    ));
    Ok(graph)
}

