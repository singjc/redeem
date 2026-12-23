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
use super::{chemistry::*, context::*, forward::*, heads::*, lowering::*, pair::*, tensor_table::*, transformer::*};

pub fn build_foundation_post_encoder_graph(
    metadata: &FoundationCheckpointMetadata,
    tensors: &FoundationTensorTable,
) -> redeem_onnx::Result<OnnxGraph> {
    let pair_chain = build_foundation_pair_interaction_chain_graph(metadata, tensors)?;
    let normalization = build_foundation_output_normalization_graph(metadata, tensors)?;
    let tokens = metadata.model.peptide.max_sequence_len + 4;
    let model_dim = metadata.model.peptide.model_dim;
    let mut graph = OnnxGraph::new("redeem_foundation_post_encoder");
    for input in pair_chain.inputs() {
        graph.add_input(&input.name, input.elem_type, input.shape.clone());
    }
    compose_fragment(
        &mut graph,
        &pair_chain,
        "pair_chain",
        HashMap::from([
            (
                "contextual_task_tokens".to_string(),
                "contextual_task_tokens".to_string(),
            ),
            (
                "residue_embeddings".to_string(),
                "residue_embeddings".to_string(),
            ),
            (
                "relative_pair_chemistry".to_string(),
                "relative_pair_chemistry".to_string(),
            ),
            (
                "relative_pair_features".to_string(),
                "relative_pair_features".to_string(),
            ),
            ("token_mask".to_string(), "token_mask".to_string()),
            ("pair_mask".to_string(), "pair_mask".to_string()),
        ]),
        HashMap::from([
            ("residue_hidden".to_string(), "residue_hidden".to_string()),
            ("pair_state".to_string(), "pair_state".to_string()),
        ]),
    );
    compose_fragment(
        &mut graph,
        &normalization,
        "output_normalization",
        HashMap::from([
            ("hidden".to_string(), "residue_hidden".to_string()),
            ("token_mask".to_string(), "token_mask".to_string()),
        ]),
        HashMap::from([("output_hidden".to_string(), "normalized_hidden".to_string())]),
    );
    graph.add_output(Value::new(
        "normalized_hidden",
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

/// Compose the post-encoder boundary with the exact native MS2 specialist head.
///
/// This is intentionally bounded at the post-context head. The native context and fragment
/// transformer paths are not lowered here, so callers must provide contextual residue states and
/// the MS2 task representation at this boundary. No placeholder tensors or fabricated weights are
/// introduced.
pub fn build_foundation_ms2_composed_graph(
    metadata: &FoundationCheckpointMetadata,
    tensors: &FoundationTensorTable,
) -> redeem_onnx::Result<OnnxGraph> {
    let post_encoder = build_foundation_post_encoder_graph(metadata, tensors)?;
    let specialist = build_foundation_ms2_specialist_head_graph(metadata, tensors)?;
    let tokens = metadata.model.peptide.max_sequence_len + 4;
    let d = metadata.model.peptide.model_dim;
    let channels = metadata.model.peptide.ms2_fragment_channels;
    let specialist_config = &metadata.model.specialists;
    if !specialist_config.enabled || !specialist_config.ms2 {
        return Err(redeem_onnx::Error::InvalidGraph(
            "native MS2 specialist is disabled in checkpoint configuration".into(),
        ));
    }
    if specialist_config.ms2_fragment_tokens {
        return Err(redeem_onnx::Error::InvalidGraph(
            "native MS2 composed export does not support fragment-token mode".into(),
        ));
    }
    if !specialist_config.ms2_residual_blend {
        return Err(redeem_onnx::Error::InvalidGraph(
            "native MS2 composed export requires ms2_residual_blend; the unblended specialist output is not supported".into(),
        ));
    }
    let mut graph = OnnxGraph::new("redeem_foundation_ms2_composed");

    for input in post_encoder.inputs() {
        graph.add_input(&input.name, input.elem_type, input.shape.clone());
    }
    graph.add_input(
        "residue_mask",
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch"), Dim::from("sequence")]),
    );
    graph.add_input(
        "cleavage_mask",
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch"), Dim::from("cleavage")]),
    );
    for (name, ty) in [
        ("instrument_ids", TensorElementType::Uint32),
        ("charge", TensorElementType::Float32),
        ("charge_present", TensorElementType::Float32),
        ("precursor_mz", TensorElementType::Float32),
        ("precursor_mz_present", TensorElementType::Float32),
        ("nce", TensorElementType::Float32),
        ("nce_present", TensorElementType::Float32),
    ] {
        graph.add_input(name.to_string(), ty, Shape::from_dims([Dim::from("batch")]));
    }
    for (name, expected) in [
        (
            "specialists.ms2.instrument_embedding",
            vec![metadata.model.peptide.instrument_vocab_size, 32],
        ),
        ("specialists.ms2.context_projection.weight", vec![d, 38]),
        ("specialists.ms2.context_projection.bias", vec![d]),
        ("specialists.ms2.input_norm.weight", vec![d]),
        ("specialists.ms2.input_norm.bias", vec![d]),
        (
            "heads.ms2.hidden.weight",
            vec![metadata.model.peptide.transformer_ff_dim, 3 * d],
        ),
        (
            "heads.ms2.hidden.bias",
            vec![metadata.model.peptide.transformer_ff_dim],
        ),
        (
            "heads.ms2.output.weight",
            vec![channels, metadata.model.peptide.transformer_ff_dim],
        ),
        ("heads.ms2.output.bias", vec![channels]),
        ("specialists.ms2.blend_gate.weight", vec![channels, d]),
        ("specialists.ms2.blend_gate.bias", vec![channels]),
    ] {
        let init = tensors
            .initializer(name, name)
            .map_err(|e| redeem_onnx::Error::InvalidGraph(e.to_string()))?;
        if init.dims != expected.iter().map(|v| *v as i64).collect::<Vec<_>>() {
            return Err(redeem_onnx::Error::InvalidGraph(format!(
                "{name} has shape {:?}, expected {expected:?}",
                init.dims
            )));
        }
        graph.add_initializer(init);
    }
    for (name, value) in [
        ("ms2.scale.charge", 6.0),
        ("ms2.scale.mz", 2000.0),
        ("ms2.scale.nce", 50.0),
    ] {
        graph.add_initializer(
            TensorData::from_f32(name, &[], &[value])
                .map_err(|error| redeem_onnx::Error::InvalidGraph(error.to_string()))?,
        );
    }
    compose_fragment(
        &mut graph,
        &post_encoder,
        "post_encoder",
        HashMap::from([
            (
                "contextual_task_tokens".into(),
                "contextual_task_tokens".into(),
            ),
            ("residue_embeddings".into(), "residue_embeddings".into()),
            (
                "relative_pair_chemistry".into(),
                "relative_pair_chemistry".into(),
            ),
            (
                "relative_pair_features".into(),
                "relative_pair_features".into(),
            ),
            ("token_mask".into(), "token_mask".into()),
            ("pair_mask".into(), "pair_mask".into()),
        ]),
        HashMap::from([("normalized_hidden".into(), "normalized_hidden".into())]),
    );
    let hidden = Value::new(
        "normalized_hidden",
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch"), Dim::from("tokens"), Dim::from(d)]),
    );
    let ms2_embedding = ops::slice_i64(
        &mut graph,
        hidden.clone(),
        &[2],
        &[3],
        Some(&[1]),
        None,
        "ms2_embedding_slice",
    )?;
    let ms2_embedding = ops::squeeze_axes(&mut graph, ms2_embedding, &[1], "ms2_embedding")?;
    let mut contextual_residues = ops::slice_i64(
        &mut graph,
        hidden,
        &[4],
        &[tokens as i64],
        Some(&[1]),
        None,
        "contextual_residue_embeddings",
    )?;
    let instrument_ids = ops::cast(
        &mut graph,
        Value::new(
            "instrument_ids",
            TensorElementType::Uint32,
            Shape::from_dims([Dim::from("batch")]),
        ),
        TensorElementType::Int64,
        "instrument_ids_i64",
    )?;
    let instrument = ops::gather(
        &mut graph,
        "specialists.ms2.instrument_embedding",
        instrument_ids,
        0,
        "ms2_instrument",
    )?;
    let charge = ops::div(
        &mut graph,
        Value::new(
            "charge",
            TensorElementType::Float32,
            Shape::from_dims([Dim::from("batch")]),
        ),
        "ms2.scale.charge",
        "ms2_charge",
    )?;
    let mz = ops::div(
        &mut graph,
        Value::new(
            "precursor_mz",
            TensorElementType::Float32,
            Shape::from_dims([Dim::from("batch")]),
        ),
        "ms2.scale.mz",
        "ms2_mz",
    )?;
    let nce = ops::div(
        &mut graph,
        Value::new(
            "nce",
            TensorElementType::Float32,
            Shape::from_dims([Dim::from("batch")]),
        ),
        "ms2.scale.nce",
        "ms2_nce",
    )?;
    let charge_present = Value::new(
        "charge_present",
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch")]),
    );
    let mz_present = Value::new(
        "precursor_mz_present",
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch")]),
    );
    let nce_present = Value::new(
        "nce_present",
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch")]),
    );
    let charge_2d = ops::unsqueeze_axes(&mut graph, charge, &[1], "ms2_charge_2d")?;
    let charge_present_2d =
        ops::unsqueeze_axes(&mut graph, charge_present, &[1], "ms2_charge_present_2d")?;
    let mz_2d = ops::unsqueeze_axes(&mut graph, mz, &[1], "ms2_mz_2d")?;
    let mz_present_2d = ops::unsqueeze_axes(&mut graph, mz_present, &[1], "ms2_mz_present_2d")?;
    let nce_2d = ops::unsqueeze_axes(&mut graph, nce, &[1], "ms2_nce_2d")?;
    let nce_present_2d = ops::unsqueeze_axes(&mut graph, nce_present, &[1], "ms2_nce_present_2d")?;
    let scalar = ops::concat(
        &mut graph,
        &[
            charge_2d,
            charge_present_2d,
            mz_2d,
            mz_present_2d,
            nce_2d,
            nce_present_2d,
        ],
        1,
        "ms2_scalar_context",
    )?;
    let context_features =
        ops::concat(&mut graph, &[instrument, scalar], 1, "ms2_context_features")?;
    let context_hidden = ops::linear(
        &mut graph,
        context_features,
        "specialists.ms2.context_projection.weight",
        Some("specialists.ms2.context_projection.bias"),
        "ms2_context_projection",
    )?;
    let context_hidden =
        ops::unsqueeze_axes(&mut graph, context_hidden, &[1], "ms2_context_expanded")?;
    contextual_residues = ops::add(
        &mut graph,
        contextual_residues,
        context_hidden,
        "ms2_context_added",
    )?;
    contextual_residues = ops::layer_normalization(
        &mut graph,
        contextual_residues,
        "specialists.ms2.input_norm.weight",
        Some("specialists.ms2.input_norm.bias"),
        -1,
        1e-5,
        "ms2_input_norm",
    )?;
    for index in 0..specialist_config.ms2_context_layers {
        let block = build_foundation_ms2_transformer_graph(metadata, tensors, true, index)?;
        compose_fragment(
            &mut graph,
            &block,
            &format!("ms2_context_transformer_{index}"),
            HashMap::from([
                ("hidden".into(), contextual_residues.name),
                ("token_mask".into(), "residue_mask".into()),
            ]),
            HashMap::from([("masked".into(), format!("ms2_context_{index}"))]),
        );
        graph.add_value_info(Value::new(
            format!("ms2_context_{index}"),
            TensorElementType::Float32,
            Shape::from_dims([Dim::from("batch"), Dim::from("sequence"), Dim::from(d)]),
        ));
        contextual_residues = Value::new(
            format!("ms2_context_{index}"),
            TensorElementType::Float32,
            Shape::from_dims([Dim::from("batch"), Dim::from("tokens"), Dim::from(d)]),
        );
    }
    compose_fragment(
        &mut graph,
        &specialist,
        "ms2_specialist_head",
        HashMap::from([
            (
                "contextual_residue_embeddings".into(),
                contextual_residues.name,
            ),
            ("ms2_embedding".into(), ms2_embedding.name),
            ("cleavage_mask".into(), "cleavage_mask".into()),
        ]),
        HashMap::from([
            ("ms2".into(), "specialist_ms2_masked".into()),
            ("factorized_ms2".into(), "factorized_ms2".into()),
            (
                match specialist_config.ms2_fragment_layers {
                    0 => "fragment_projection".to_owned(),
                    layers => format!("fragment_transformer_{}", layers - 1),
                },
                "fragment_hidden".into(),
            ),
        ]),
    );
    graph.add_value_info(Value::new(
        "ms2_specialist_head.left_residues",
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch"), Dim::from("cleavage"), Dim::from(d)]),
    ));
    graph.add_value_info(Value::new(
        "ms2_specialist_head.right_residues",
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch"), Dim::from("cleavage"), Dim::from(d)]),
    ));
    graph.add_value_info(Value::new(
        "ms2_specialist_head.ms2_task_expanded",
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch"), Dim::from(1usize), Dim::from(d)]),
    ));
    let normalized_hidden = Value::new(
        "normalized_hidden",
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch"), Dim::from("tokens"), Dim::from(d)]),
    );
    let left = add_runtime_end_slice(
        &mut graph,
        &normalized_hidden,
        4,
        1,
        &normalized_hidden,
        "base_left",
        Shape::from_dims([Dim::from("batch"), Dim::from("cleavage"), Dim::from(d)]),
        true,
    );
    let right = add_runtime_end_slice(
        &mut graph,
        &normalized_hidden,
        5,
        1,
        &normalized_hidden,
        "base_right",
        Shape::from_dims([Dim::from("batch"), Dim::from("cleavage"), Dim::from(d)]),
        false,
    );
    let base_task = ops::slice_i64(
        &mut graph,
        Value::new(
            "normalized_hidden",
            TensorElementType::Float32,
            Shape::from_dims([Dim::from("batch"), Dim::from("tokens"), Dim::from(d)]),
        ),
        &[2],
        &[3],
        Some(&[1]),
        None,
        "base_task_slice",
    )?;
    let base_task = ops::squeeze_axes(&mut graph, base_task, &[1], "base_task")?;
    let base_task = ops::unsqueeze_axes(&mut graph, base_task, &[1], "base_task_expanded")?;
    graph.add_initializer(
        TensorData::from_i64("base_task_batch_index", &[], &[0])
            .map_err(|e| redeem_onnx::Error::InvalidGraph(e.to_string()))?,
    );
    graph.add_initializer(
        TensorData::from_i64("base_task_shape_length_index", &[], &[1])
            .map_err(|e| redeem_onnx::Error::InvalidGraph(e.to_string()))?,
    );
    graph.add_initializer(
        TensorData::from_i64("base_task_shape_minus_five", &[], &[5])
            .map_err(|e| redeem_onnx::Error::InvalidGraph(e.to_string()))?,
    );
    graph.add_initializer(
        TensorData::from_i64("base_task_shape_unsqueeze_axes", &[1], &[0])
            .map_err(|e| redeem_onnx::Error::InvalidGraph(e.to_string()))?,
    );
    graph.add_initializer(
        TensorData::from_i64("base_task_shape_tail_dim", &[1], &[d as i64])
            .map_err(|e| redeem_onnx::Error::InvalidGraph(e.to_string()))?,
    );
    add_raw_node(
        &mut graph,
        "Shape",
        "base_task_input_shape",
        vec!["normalized_hidden".into()],
        vec![],
    );
    add_raw_node(
        &mut graph,
        "Gather",
        "base_task_batch_dim",
        vec![
            "base_task_input_shape".into(),
            "base_task_batch_index".into(),
        ],
        vec![Attribute::int("axis", 0)],
    );
    add_raw_node(
        &mut graph,
        "Gather",
        "base_task_token_dim",
        vec![
            "base_task_input_shape".into(),
            "base_task_shape_length_index".into(),
        ],
        vec![Attribute::int("axis", 0)],
    );
    add_raw_node(
        &mut graph,
        "Unsqueeze",
        "base_task_batch_vec",
        vec![
            "base_task_batch_dim".into(),
            "base_task_shape_unsqueeze_axes".into(),
        ],
        vec![],
    );
    add_raw_node(
        &mut graph,
        "Sub",
        "base_task_cleavage_dim",
        vec![
            "base_task_token_dim".into(),
            "base_task_shape_minus_five".into(),
        ],
        vec![],
    );
    add_raw_node(
        &mut graph,
        "Unsqueeze",
        "base_task_cleavage_vec",
        vec![
            "base_task_cleavage_dim".into(),
            "base_task_shape_unsqueeze_axes".into(),
        ],
        vec![],
    );
    add_raw_node(
        &mut graph,
        "Concat",
        "base_task_shape_tail",
        vec![
            "base_task_cleavage_vec".into(),
            "base_task_shape_tail_dim".into(),
        ],
        vec![Attribute::int("axis", 0)],
    );
    add_raw_node(
        &mut graph,
        "Concat",
        "base_task_shape",
        vec!["base_task_batch_vec".into(), "base_task_shape_tail".into()],
        vec![Attribute::int("axis", 0)],
    );
    add_raw_node(
        &mut graph,
        "Expand",
        "base_task_broadcast",
        vec!["base_task_expanded".into(), "base_task_shape".into()],
        vec![],
    );
    let base_task = Value::new(
        "base_task_broadcast",
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch"), Dim::from("cleavage"), Dim::from(d)]),
    );
    let base_features = ops::concat(&mut graph, &[left, right, base_task], 2, "base_features")?;
    let base_features_flat = ops::reshape_to(
        &mut graph,
        base_features,
        &[-1, (3 * d) as i64],
        "base_features_flat",
    )?;
    let base_hidden_flat = ops::linear(
        &mut graph,
        base_features_flat,
        "heads.ms2.hidden.weight",
        Some("heads.ms2.hidden.bias"),
        "base_hidden_linear_flat",
    )?;
    graph.add_initializer(
        TensorData::from_i64("ms2_shape.index_batch", &[], &[0])
            .map_err(|e| redeem_onnx::Error::InvalidGraph(e.to_string()))?,
    );
    graph.add_initializer(
        TensorData::from_i64("ms2_shape.index_length", &[], &[1])
            .map_err(|e| redeem_onnx::Error::InvalidGraph(e.to_string()))?,
    );
    graph.add_initializer(
        TensorData::from_i64("ms2_shape.axes", &[1], &[0])
            .map_err(|e| redeem_onnx::Error::InvalidGraph(e.to_string()))?,
    );
    graph.add_initializer(
        TensorData::from_i64(
            "ms2_shape.ff",
            &[1],
            &[metadata.model.peptide.transformer_ff_dim as i64],
        )
        .map_err(|e| redeem_onnx::Error::InvalidGraph(e.to_string()))?,
    );
    graph.add_initializer(
        TensorData::from_i64("ms2_shape.channels", &[1], &[channels as i64])
            .map_err(|e| redeem_onnx::Error::InvalidGraph(e.to_string()))?,
    );
    add_raw_node(
        &mut graph,
        "Shape",
        "ms2_shape.task",
        vec!["base_task_broadcast".into()],
        vec![],
    );
    for (name, index) in [
        ("ms2_shape.batch", "ms2_shape.index_batch"),
        ("ms2_shape.length", "ms2_shape.index_length"),
    ] {
        add_raw_node(
            &mut graph,
            "Gather",
            name,
            vec!["ms2_shape.task".into(), index.into()],
            vec![Attribute::int("axis", 0)],
        );
        add_raw_node(
            &mut graph,
            "Unsqueeze",
            &format!("{name}_vec"),
            vec![name.into(), "ms2_shape.axes".into()],
            vec![],
        );
    }
    add_raw_node(
        &mut graph,
        "Concat",
        "ms2_shape.hidden",
        vec![
            "ms2_shape.batch_vec".into(),
            "ms2_shape.length_vec".into(),
            "ms2_shape.ff".into(),
        ],
        vec![Attribute::int("axis", 0)],
    );
    add_raw_node(
        &mut graph,
        "Reshape",
        "base_hidden_linear",
        vec![base_hidden_flat.name, "ms2_shape.hidden".into()],
        vec![],
    );
    let base_hidden = Value::new(
        "base_hidden_linear",
        TensorElementType::Float32,
        Shape::from_dims([
            Dim::from("batch"),
            Dim::from("cleavage"),
            Dim::from(metadata.model.peptide.transformer_ff_dim),
        ]),
    );
    let base_hidden = ops::relu(&mut graph, base_hidden, "base_hidden")?;
    let base_hidden_flat = ops::reshape_to(
        &mut graph,
        base_hidden,
        &[-1, metadata.model.peptide.transformer_ff_dim as i64],
        "base_hidden_flat",
    )?;
    let base_logits_flat = ops::linear(
        &mut graph,
        base_hidden_flat,
        "heads.ms2.output.weight",
        Some("heads.ms2.output.bias"),
        "base_logits_flat",
    )?;
    add_raw_node(
        &mut graph,
        "Concat",
        "ms2_shape.logits",
        vec![
            "ms2_shape.batch_vec".into(),
            "ms2_shape.length_vec".into(),
            "ms2_shape.channels".into(),
        ],
        vec![Attribute::int("axis", 0)],
    );
    add_raw_node(
        &mut graph,
        "Reshape",
        "base_logits",
        vec![base_logits_flat.name, "ms2_shape.logits".into()],
        vec![],
    );
    let base_logits = Value::new(
        "base_logits",
        TensorElementType::Float32,
        Shape::from_dims([
            Dim::from("batch"),
            Dim::from("cleavage"),
            Dim::from(channels),
        ]),
    );
    let base = match metadata.model.peptide.ms2_output_activation {
        FoundationMs2OutputActivation::Relu => ops::relu(&mut graph, base_logits, "base_output")?,
        FoundationMs2OutputActivation::Softplus => {
            add_stable_softplus(&mut graph, "base", "base_logits", "base_output")?;
            Value::new(
                "base_output",
                TensorElementType::Float32,
                Shape::from_dims([
                    Dim::from("batch"),
                    Dim::from("cleavage"),
                    Dim::from(channels),
                ]),
            )
        }
    };
    let gate_input = ops::reshape_to(
        &mut graph,
        Value::new(
            "fragment_hidden",
            TensorElementType::Float32,
            Shape::from_dims([Dim::from("batch"), Dim::from("cleavage"), Dim::from(d)]),
        ),
        &[-1, d as i64],
        "blend_gate_input_flat",
    )?;
    let gate_logits_flat = ops::linear(
        &mut graph,
        gate_input,
        "specialists.ms2.blend_gate.weight",
        Some("specialists.ms2.blend_gate.bias"),
        "blend_gate_logits_flat",
    )?;
    add_raw_node(
        &mut graph,
        "Reshape",
        "blend_gate_logits",
        vec![gate_logits_flat.name, "ms2_shape.logits".into()],
        vec![],
    );
    let gate_logits = Value::new(
        "blend_gate_logits",
        TensorElementType::Float32,
        Shape::from_dims([
            Dim::from("batch"),
            Dim::from("cleavage"),
            Dim::from(channels),
        ]),
    );
    let gate = ops::sigmoid(&mut graph, gate_logits, "blend_gate_sigmoid")?;
    graph.add_initializer(
        TensorData::from_f32("blend_gate_two", &[], &[2.0])
            .map_err(|e| redeem_onnx::Error::InvalidGraph(e.to_string()))?,
    );
    graph.add_initializer(
        TensorData::from_f32("blend_gate_minus_one", &[], &[-1.0])
            .map_err(|e| redeem_onnx::Error::InvalidGraph(e.to_string()))?,
    );
    add_raw_node(
        &mut graph,
        "Mul",
        "blend_gate_scaled",
        vec![gate.name.clone(), "blend_gate_two".into()],
        vec![],
    );
    add_raw_node(
        &mut graph,
        "Add",
        "blend_gate_affine",
        vec!["blend_gate_scaled".into(), "blend_gate_minus_one".into()],
        vec![],
    );
    add_raw_node(
        &mut graph,
        "Sub",
        "ms2_delta",
        vec!["factorized_ms2".into(), "base_output".into()],
        vec![],
    );
    add_raw_node(
        &mut graph,
        "Mul",
        "ms2_delta_blended",
        vec!["blend_gate_affine".into(), "ms2_delta".into()],
        vec![],
    );
    add_raw_node(
        &mut graph,
        "Add",
        "ms2_blended",
        vec!["base_output".into(), "ms2_delta_blended".into()],
        vec![],
    );
    add_raw_node(
        &mut graph,
        "Relu",
        "ms2_blended_relu",
        vec!["ms2_blended".into()],
        vec![],
    );
    let mask = ops::unsqueeze_axes(
        &mut graph,
        Value::new(
            "cleavage_mask",
            TensorElementType::Float32,
            Shape::from_dims([Dim::from("batch"), Dim::from("cleavage")]),
        ),
        &[2],
        "final_cleavage_mask",
    )?;
    let output = ops::mul(
        &mut graph,
        Value::new(
            "ms2_blended_relu",
            TensorElementType::Float32,
            Shape::from_dims([
                Dim::from("batch"),
                Dim::from("cleavage"),
                Dim::from(channels),
            ]),
        ),
        mask,
        "ms2",
    )?;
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

/// Compose the native post-encoder boundary with the RT specialist.
///
/// The six inputs are intentionally unchanged from `build_foundation_post_encoder_graph`.
/// Only the specialist's explicit six-element context is added. The specialist consumes the
/// post-encoder's normalized hidden state, rather than re-exposing or fabricating an upstream
/// hidden input.
pub fn build_foundation_rt_composed_graph(
    metadata: &FoundationCheckpointMetadata,
    tensors: &FoundationTensorTable,
) -> redeem_onnx::Result<OnnxGraph> {
    let post_encoder = build_foundation_post_encoder_graph(metadata, tensors)?;
    let specialist = build_foundation_rt_specialist_graph(metadata, tensors)?;
    let tokens = metadata.model.peptide.max_sequence_len + 4;
    let model_dim = metadata.model.peptide.model_dim;
    let mut graph = OnnxGraph::new("redeem_foundation_rt_composed");

    for input in post_encoder.inputs() {
        graph.add_input(&input.name, input.elem_type, input.shape.clone());
    }
    let rt_context = specialist
        .inputs()
        .iter()
        .find(|input| input.name == "rt_context")
        .expect("RT specialist graph must expose rt_context");
    graph.add_input(
        &rt_context.name,
        rt_context.elem_type,
        rt_context.shape.clone(),
    );

    compose_fragment(
        &mut graph,
        &post_encoder,
        "post_encoder",
        HashMap::from([
            (
                "contextual_task_tokens".to_string(),
                "contextual_task_tokens".to_string(),
            ),
            (
                "residue_embeddings".to_string(),
                "residue_embeddings".to_string(),
            ),
            (
                "relative_pair_chemistry".to_string(),
                "relative_pair_chemistry".to_string(),
            ),
            (
                "relative_pair_features".to_string(),
                "relative_pair_features".to_string(),
            ),
            ("token_mask".to_string(), "token_mask".to_string()),
            ("pair_mask".to_string(), "pair_mask".to_string()),
        ]),
        HashMap::from([
            (
                "normalized_hidden".to_string(),
                "normalized_hidden".to_string(),
            ),
            ("pair_state".to_string(), "pair_state".to_string()),
        ]),
    );
    compose_fragment(
        &mut graph,
        &specialist,
        "rt_specialist",
        HashMap::from([
            ("hidden".to_string(), "normalized_hidden".to_string()),
            ("rt_context".to_string(), "rt_context".to_string()),
        ]),
        HashMap::from([("rt".to_string(), "rt".to_string())]),
    );

    graph.add_output(Value::new(
        "rt",
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch"), Dim::from(1usize)]),
    ));
    graph.add_output(Value::new(
        "normalized_hidden",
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

/// Compose the post-encoder boundary with the complete native mobility/CCS specialist path.
pub fn build_foundation_ccs_composed_graph(
    metadata: &FoundationCheckpointMetadata,
    tensors: &FoundationTensorTable,
) -> redeem_onnx::Result<OnnxGraph> {
    let post_encoder = build_foundation_post_encoder_graph(metadata, tensors)?;
    let specialist = build_foundation_ccs_specialist_graph(metadata, tensors)?;
    let tokens = metadata.model.peptide.max_sequence_len + 4;
    let d = metadata.model.peptide.model_dim;
    let mut graph = OnnxGraph::new("redeem_foundation_ccs_composed");
    for input in post_encoder.inputs() {
        graph.add_input(&input.name, input.elem_type, input.shape.clone());
    }
    graph.add_input(
        "ccs_context",
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch"), Dim::from(6usize)]),
    );
    compose_fragment(
        &mut graph,
        &post_encoder,
        "post_encoder",
        HashMap::from([
            (
                "contextual_task_tokens".into(),
                "contextual_task_tokens".into(),
            ),
            ("residue_embeddings".into(), "residue_embeddings".into()),
            (
                "relative_pair_chemistry".into(),
                "relative_pair_chemistry".into(),
            ),
            (
                "relative_pair_features".into(),
                "relative_pair_features".into(),
            ),
            ("token_mask".into(), "token_mask".into()),
            ("pair_mask".into(), "pair_mask".into()),
        ]),
        HashMap::from([
            ("normalized_hidden".into(), "normalized_hidden".into()),
            ("pair_state".into(), "pair_state".into()),
        ]),
    );
    let hidden = Value::new(
        "normalized_hidden",
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch"), Dim::from("tokens"), Dim::from(d)]),
    );
    let ccs_embedding = add_named_slice_i64(
        &mut graph,
        &hidden,
        &[1],
        &[2],
        &[1],
        "ccs_embedding_slice",
        Shape::from_dims([Dim::from("batch"), Dim::from(1usize), Dim::from(d)]),
    );
    let ccs_embedding = add_named_squeeze_axes(
        &mut graph,
        &ccs_embedding,
        &[1],
        "ccs_embedding",
        Shape::from_dims([Dim::from("batch"), Dim::from(d)]),
    );
    let global_embedding = add_named_slice_i64(
        &mut graph,
        &hidden,
        &[3],
        &[4],
        &[1],
        "global_embedding_slice",
        Shape::from_dims([Dim::from("batch"), Dim::from(1usize), Dim::from(d)]),
    );
    let global_embedding = add_named_squeeze_axes(
        &mut graph,
        &global_embedding,
        &[1],
        "global_embedding",
        Shape::from_dims([Dim::from("batch"), Dim::from(d)]),
    );
    let residue_embeddings = add_named_slice_i64(
        &mut graph,
        &hidden,
        &[4],
        &[tokens as i64],
        &[1],
        "ccs_residue_embeddings",
        Shape::from_dims([Dim::from("batch"), Dim::from("sequence"), Dim::from(d)]),
    );
    let token_mask = Value::new(
        "token_mask",
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch"), Dim::from("tokens")]),
    );
    let residue_mask = add_named_slice_i64(
        &mut graph,
        &token_mask,
        &[4],
        &[tokens as i64],
        &[1],
        "residue_mask",
        Shape::from_dims([Dim::from("batch"), Dim::from("sequence")]),
    );
    compose_fragment(
        &mut graph,
        &specialist,
        "ccs_specialist",
        HashMap::from([
            ("ccs_embedding".into(), ccs_embedding.name),
            ("global_embedding".into(), global_embedding.name),
            ("residue_embeddings".into(), residue_embeddings.name),
            ("pair_embeddings".into(), "pair_state".into()),
            ("residue_mask".into(), "residue_mask".into()),
            ("ccs_context".into(), "ccs_context".into()),
        ]),
        HashMap::from([("ccs".into(), "ccs".into())]),
    );
    graph.add_output(Value::new(
        "ccs",
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch"), Dim::from(1usize)]),
    ));
    Ok(graph)
}

pub(crate) fn compose_fragment(
    graph: &mut OnnxGraph,
    fragment: &OnnxGraph,
    prefix: &str,
    input_map: HashMap<String, String>,
    output_map: HashMap<String, String>,
) {
    let mut initializer_map = HashMap::new();
    for initializer in fragment.initializers() {
        let source = initializer.tensor.name.clone();
        let target = if let Some(existing) = graph
            .initializers()
            .iter()
            .find(|existing| existing.tensor.name == source)
        {
            if existing.tensor.elem_type == initializer.tensor.elem_type
                && existing.tensor.dims == initializer.tensor.dims
                && existing.tensor.raw_data == initializer.tensor.raw_data
            {
                source.clone()
            } else {
                let mut candidate = format!("{prefix}.{source}");
                let mut suffix = 1usize;
                while graph.has_initializer(&candidate) {
                    candidate = format!("{prefix}.{source}.{suffix}");
                    suffix += 1;
                }
                let mut renamed = initializer.tensor.clone();
                renamed.name = candidate.clone();
                graph.add_initializer(renamed);
                candidate
            }
        } else {
            graph.add_initializer(initializer.tensor.clone());
            source.clone()
        };
        initializer_map.insert(source, target);
    }
    let fragment_inputs: std::collections::HashSet<String> = fragment
        .inputs()
        .iter()
        .map(|input| input.name.clone())
        .collect();
    let graph_inputs: std::collections::HashSet<String> = graph
        .inputs()
        .iter()
        .map(|input| input.name.clone())
        .collect();
    let graph_outputs: std::collections::HashSet<String> = graph
        .nodes()
        .iter()
        .flat_map(|node| node.outputs.iter().cloned())
        .collect();
    let rename_input = |name: &str| {
        if fragment_inputs.contains(name) {
            input_map
                .get(name)
                .cloned()
                .or_else(|| graph_inputs.contains(name).then(|| name.to_string()))
                .unwrap_or_else(|| format!("{prefix}.{name}"))
        } else {
            initializer_map
                .get(name)
                .cloned()
                .or_else(|| output_map.get(name).cloned())
                .or_else(|| graph_outputs.contains(name).then(|| name.to_string()))
                .unwrap_or_else(|| format!("{prefix}.{name}"))
        }
    };
    let rename_output = |name: &str| {
        output_map
            .get(name)
            .cloned()
            .unwrap_or_else(|| format!("{prefix}.{name}"))
    };
    for value in fragment.value_info() {
        let name = if fragment_inputs.contains(&value.name) {
            rename_input(&value.name)
        } else {
            rename_output(&value.name)
        };
        graph.add_value_info(Value::new(name, value.elem_type, value.shape.clone()));
    }
    for node in fragment.nodes() {
        // The forward graph builds the post-encoder once under `encoder_backbone` and then
        // composes CCS and MS2 heads that historically carried private copies of the same
        // fragment. Their final values are the shared `normalized_hidden`/`pair_state` outputs.
        // Skip only the nested post-encoder section when those outputs already exist.
        if (prefix == "ccs_composed" || prefix == "ms2_composed")
            && node.name.starts_with("post_encoder.")
        {
            continue;
        }
        graph.add_node(Node {
            name: format!("{prefix}.{}", node.name),
            op_type: node.op_type.clone(),
            domain: node.domain.clone(),
            inputs: node.inputs.iter().map(|name| rename_input(name)).collect(),
            outputs: node
                .outputs
                .iter()
                .map(|name| rename_output(name))
                .collect(),
            attributes: node.attributes.clone(),
        });
    }
}

