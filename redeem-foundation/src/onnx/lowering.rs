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
use super::{chemistry::*, composed::*, context::*, forward::*, heads::*, pair::*, tensor_table::*, transformer::*};

pub(crate) fn splice_encoder_graph(
    graph: &mut OnnxGraph,
    fragment: &OnnxGraph,
    prefix: &str,
    input_map: HashMap<String, String>,
    output_map: HashMap<String, String>,
) {
    compose_fragment(graph, fragment, prefix, input_map, output_map);
}

/// Append one exact checkpoint-backed graph-message layer to an owning encoder graph.
#[cfg(feature = "onnx-export")]
pub(crate) fn append_graph_message_layer(
    graph: &mut OnnxGraph,
    metadata: &FoundationCheckpointMetadata,
    tensors: &FoundationTensorTable,
    layer: usize,
    hidden: &str,
    adjacency: &str,
    atom_mask: &str,
    output: &str,
) -> redeem_onnx::Result<()> {
    let fragment = build_foundation_graph_message_graph(metadata, tensors, layer)?;
    splice_encoder_graph(
        graph,
        &fragment,
        &format!("graph_message_{layer}"),
        HashMap::from([
            ("atom_hidden".to_string(), hidden.to_string()),
            ("adjacency".to_string(), adjacency.to_string()),
            ("atom_mask".to_string(), atom_mask.to_string()),
        ]),
        HashMap::from([("masked_atom_hidden".to_string(), output.to_string())]),
    );
    Ok(())
}

/// Append the exact masked graph-to-residue projection after graph-message layers.
#[cfg(feature = "onnx-export")]
pub(crate) fn append_graph_to_residue_pooling(
    graph: &mut OnnxGraph,
    metadata: &FoundationCheckpointMetadata,
    tensors: &FoundationTensorTable,
    atom_hidden: &str,
    atom_mask: &str,
    raw_chemistry: &str,
    output: &str,
) -> redeem_onnx::Result<()> {
    let fragment = build_foundation_graph_to_residue_pooling_graph(metadata, tensors)?;
    splice_encoder_graph(
        graph,
        &fragment,
        "graph_to_residue",
        HashMap::from([
            ("atom_hidden".to_string(), atom_hidden.to_string()),
            ("atom_mask".to_string(), atom_mask.to_string()),
            ("raw_chemistry".to_string(), raw_chemistry.to_string()),
        ]),
        HashMap::from([("residue_hidden".to_string(), output.to_string())]),
    );
    Ok(())
}

/// Append residue identity/position embeddings, input normalization, and residue masking.
#[cfg(feature = "onnx-export")]
pub(crate) fn append_sequence_embedding(
    graph: &mut OnnxGraph,
    metadata: &FoundationCheckpointMetadata,
    tensors: &FoundationTensorTable,
    chemistry: &str,
    residue_ids: &str,
    residue_mask: &str,
    output: &str,
) -> redeem_onnx::Result<()> {
    let fragment = build_foundation_residue_embedding_graph(metadata, tensors)?;
    splice_encoder_graph(
        graph,
        &fragment,
        "sequence_embedding",
        HashMap::from([
            ("residue_chemistry".to_string(), chemistry.to_string()),
            ("residue_ids".to_string(), residue_ids.to_string()),
            ("residue_mask".to_string(), residue_mask.to_string()),
        ]),
        HashMap::from([("residue_hidden".to_string(), output.to_string())]),
    );
    Ok(())
}

/// Append exact checkpoint-backed pair-state initialization and its explicit mask inputs.
#[cfg(feature = "onnx-export")]
pub(crate) fn append_pair_initialization(
    graph: &mut OnnxGraph,
    metadata: &FoundationCheckpointMetadata,
    tensors: &FoundationTensorTable,
    task_tokens: &str,
    residue_embeddings: &str,
    chemistry: &str,
    relative_features: &str,
    pair_mask: &str,
    output: &str,
) -> redeem_onnx::Result<()> {
    let fragment = build_foundation_pair_initialization_graph(metadata, tensors)?;
    splice_encoder_graph(
        graph,
        &fragment,
        "pair_initialization",
        HashMap::from([
            (
                "contextual_task_tokens".to_string(),
                task_tokens.to_string(),
            ),
            (
                "residue_embeddings".to_string(),
                residue_embeddings.to_string(),
            ),
            ("relative_pair_chemistry".to_string(), chemistry.to_string()),
            (
                "relative_pair_features".to_string(),
                relative_features.to_string(),
            ),
            ("pair_mask".to_string(), pair_mask.to_string()),
        ]),
        HashMap::from([("pair_state".to_string(), output.to_string())]),
    );
    Ok(())
}

/// Append the exact pair interaction chain and final residue output normalization.
#[cfg(feature = "onnx-export")]
pub(crate) fn append_pair_interaction_chain(
    graph: &mut OnnxGraph,
    metadata: &FoundationCheckpointMetadata,
    tensors: &FoundationTensorTable,
    task_tokens: &str,
    residue_embeddings: &str,
    chemistry: &str,
    relative_features: &str,
    token_mask: &str,
    pair_mask: &str,
    normalized_hidden: &str,
    pair_state: &str,
) -> redeem_onnx::Result<()> {
    let fragment = build_foundation_post_encoder_graph(metadata, tensors)?;
    splice_encoder_graph(
        graph,
        &fragment,
        "post_encoder",
        HashMap::from([
            (
                "contextual_task_tokens".to_string(),
                task_tokens.to_string(),
            ),
            (
                "residue_embeddings".to_string(),
                residue_embeddings.to_string(),
            ),
            ("relative_pair_chemistry".to_string(), chemistry.to_string()),
            (
                "relative_pair_features".to_string(),
                relative_features.to_string(),
            ),
            ("token_mask".to_string(), token_mask.to_string()),
            ("pair_mask".to_string(), pair_mask.to_string()),
        ]),
        HashMap::from([
            (
                "normalized_hidden".to_string(),
                normalized_hidden.to_string(),
            ),
            ("pair_state".to_string(), pair_state.to_string()),
        ]),
    );
    Ok(())
}

/// Append checkpoint-backed contextual RT/CCS/MS2 task tokens from the public 13-input context.
#[cfg(feature = "onnx-export")]
pub(crate) fn append_contextual_task_tokens(
    graph: &mut OnnxGraph,
    metadata: &FoundationCheckpointMetadata,
    tensors: &FoundationTensorTable,
    output: &str,
) -> redeem_onnx::Result<()> {
    let fragment = build_foundation_contextual_task_tokens_graph(metadata, tensors)?;
    let names = [
        "charge",
        "charge_present",
        "precursor_mz",
        "precursor_mz_present",
        "nce",
        "nce_present",
        "instrument_ids",
        "instrument_present",
    ];
    let input_map = names
        .iter()
        .map(|name| ((*name).to_string(), (*name).to_string()))
        .collect();
    splice_encoder_graph(
        graph,
        &fragment,
        "contextual_task_tokens",
        input_map,
        HashMap::from([("contextual_task_tokens".to_string(), output.to_string())]),
    );
    Ok(())
}

/// Compose the validated contextual-task and pair-interaction fragments at their shared encoder
/// boundary. Residue chemistry lowering remains an explicit input until the atom-to-residue bridge
/// is wired into the owning model graph.
pub(crate) fn build_foundation_encoder_backbone_graph(
    metadata: &FoundationCheckpointMetadata,
    tensors: &FoundationTensorTable,
) -> redeem_onnx::Result<OnnxGraph> {
    let task = build_foundation_contextual_task_tokens_graph(metadata, tensors)?;
    let post = build_foundation_post_encoder_graph(metadata, tensors)?;
    let mut graph = OnnxGraph::new("redeem_foundation_encoder_backbone");
    for input in task.inputs() {
        graph.add_input(&input.name, input.elem_type, input.shape.clone());
    }
    graph.add_input(
        "residue_embeddings",
        TensorElementType::Float32,
        Shape::from_dims([
            Dim::from("batch"),
            Dim::from("sequence"),
            Dim::from(metadata.model.peptide.model_dim),
        ]),
    );
    graph.add_input(
        "relative_pair_chemistry",
        TensorElementType::Float32,
        Shape::from_dims([
            Dim::from("batch"),
            Dim::from("tokens"),
            Dim::from(metadata.model.peptide.atom_feature_dim),
        ]),
    );
    graph.add_input(
        "relative_pair_features",
        TensorElementType::Float32,
        Shape::from_dims([
            Dim::from(1usize),
            Dim::from("tokens"),
            Dim::from("tokens"),
            Dim::from(6usize),
        ]),
    );
    graph.add_input(
        "token_mask",
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch"), Dim::from("tokens")]),
    );
    graph.add_input(
        "pair_mask",
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch"), Dim::from("tokens"), Dim::from("tokens")]),
    );
    splice_encoder_graph(
        &mut graph,
        &task,
        "contextual_task_tokens",
        HashMap::from([
            ("charge".into(), "charge".into()),
            ("charge_present".into(), "charge_present".into()),
            ("precursor_mz".into(), "precursor_mz".into()),
            ("precursor_mz_present".into(), "precursor_mz_present".into()),
            ("nce".into(), "nce".into()),
            ("nce_present".into(), "nce_present".into()),
            ("instrument_ids".into(), "instrument_ids".into()),
            ("instrument_present".into(), "instrument_present".into()),
        ]),
        HashMap::from([(
            "contextual_task_tokens".into(),
            "contextual_task_tokens".into(),
        )]),
    );
    splice_encoder_graph(
        &mut graph,
        &post,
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
    Ok(graph)
}

/// Append the checkpoint-backed atom feature projection at the start of the chemistry bridge.
#[cfg(feature = "onnx-export")]
pub(crate) fn append_atom_input_projection(
    graph: &mut OnnxGraph,
    metadata: &FoundationCheckpointMetadata,
    tensors: &FoundationTensorTable,
    atom_features_flat: &str,
    output: &str,
) -> redeem_onnx::Result<()> {
    let fragment = build_foundation_atom_input_gemm_graph(metadata, tensors)?;
    splice_encoder_graph(
        graph,
        &fragment,
        "atom_input",
        HashMap::from([(
            "atom_features_flat".to_string(),
            atom_features_flat.to_string(),
        )]),
        HashMap::from([("atom_hidden".to_string(), output.to_string())]),
    );
    Ok(())
}

/// Append the native atom-mask broadcast over a four-dimensional atom-hidden tensor.
#[cfg(feature = "onnx-export")]
pub(crate) fn append_atom_mask(
    graph: &mut OnnxGraph,
    metadata: &FoundationCheckpointMetadata,
    atom_hidden: &str,
    atom_mask: &str,
    output: &str,
) -> redeem_onnx::Result<()> {
    let fragment = build_foundation_flat_atom_mask_graph(metadata)?;
    splice_encoder_graph(
        graph,
        &fragment,
        "atom_mask",
        HashMap::from([
            ("atom_hidden".to_string(), atom_hidden.to_string()),
            ("atom_mask".to_string(), atom_mask.to_string()),
        ]),
        HashMap::from([("masked_atom_hidden".to_string(), output.to_string())]),
    );
    Ok(())
}

/// Append every configured graph-message layer in order over shaped atom tensors.
#[cfg(feature = "onnx-export")]
pub(crate) fn append_graph_message_loop(
    graph: &mut OnnxGraph,
    metadata: &FoundationCheckpointMetadata,
    tensors: &FoundationTensorTable,
    graph_layers: usize,
    adjacency: &str,
    atom_mask: &str,
    initial_hidden: &str,
    output: &str,
) -> redeem_onnx::Result<()> {
    if graph_layers == 0 {
        return Err(redeem_onnx::Error::InvalidGraph(
            "Foundation encoder graph-message loop requires at least one configured layer".into(),
        ));
    }
    let mut current = initial_hidden.to_string();
    for layer in 0..graph_layers {
        let next = if layer + 1 == graph_layers {
            output.to_string()
        } else {
            format!("graph_hidden_{layer}")
        };
        append_graph_message_layer(
            graph, metadata, tensors, layer, &current, adjacency, atom_mask, &next,
        )?;
        current = next;
    }
    Ok(())
}

/// Reshape public `[B,L,A,*]` atom tensors to the native flattened graph contracts.
#[cfg(feature = "onnx-export")]
pub(crate) fn append_atom_tensor_reshapes(
    graph: &mut OnnxGraph,
    metadata: &FoundationCheckpointMetadata,
    atom_features: &str,
    adjacency: &str,
    atom_mask: &str,
    features_output: &str,
    adjacency_output: &str,
    mask_output: &str,
) -> redeem_onnx::Result<()> {
    let atoms = metadata.model.peptide.max_atoms_per_residue as i64;
    let features = metadata.model.peptide.atom_feature_dim as i64;
    for (name, values) in [
        ("atom_features_shape", vec![-1, atoms, features]),
        ("adjacency_shape", vec![-1, atoms, atoms]),
        ("atom_mask_shape", vec![-1, atoms]),
    ] {
        graph.add_initializer(
            TensorData::from_i64(name, &[values.len() as i64], &values)
                .map_err(|e| redeem_onnx::Error::InvalidGraph(e.to_string()))?,
        );
    }
    add_raw_node(
        graph,
        "Reshape",
        features_output,
        vec![atom_features.into(), "atom_features_shape".into()],
        vec![],
    );
    add_raw_node(
        graph,
        "Reshape",
        adjacency_output,
        vec![adjacency.into(), "adjacency_shape".into()],
        vec![],
    );
    add_raw_node(
        graph,
        "Reshape",
        mask_output,
        vec![atom_mask.into(), "atom_mask_shape".into()],
        vec![],
    );
    Ok(())
}

/// Compose the exact atom chemistry path through graph-message pooling.
#[cfg(feature = "onnx-export")]
pub(crate) fn build_foundation_atom_residue_graph(
    metadata: &FoundationCheckpointMetadata,
    tensors: &FoundationTensorTable,
) -> redeem_onnx::Result<OnnxGraph> {
    let atoms = metadata.model.peptide.max_atoms_per_residue;
    let features = metadata.model.peptide.atom_feature_dim;
    let mut graph = OnnxGraph::new("redeem_foundation_atom_residue");
    graph.add_input(
        "atom_features_flat",
        TensorElementType::Float32,
        Shape::from_dims([
            Dim::from("batch_atoms"),
            Dim::from(atoms),
            Dim::from(features),
        ]),
    );
    graph.add_input(
        "adjacency",
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch_atoms"), Dim::from(atoms), Dim::from(atoms)]),
    );
    graph.add_input(
        "atom_mask",
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch_atoms"), Dim::from(atoms)]),
    );
    graph.add_input(
        "raw_chemistry",
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch_atoms"), Dim::from(features)]),
    );
    graph.add_initializer(
        TensorData::from_i64("atom_features_gemm_shape", &[2], &[-1, features as i64])
            .map_err(|e| redeem_onnx::Error::InvalidGraph(e.to_string()))?,
    );
    add_raw_node(
        &mut graph,
        "Reshape",
        "atom_features_gemm_input",
        vec![
            "atom_features_flat".into(),
            "atom_features_gemm_shape".into(),
        ],
        vec![],
    );
    append_atom_input_projection(
        &mut graph,
        metadata,
        tensors,
        "atom_features_gemm_input",
        "atom_hidden_projected",
    )?;
    let hidden = metadata.model.peptide.graph_hidden_dim;
    graph.add_initializer(
        TensorData::from_i64(
            "atom_hidden_shape",
            &[3],
            &[-1, atoms as i64, hidden as i64],
        )
        .map_err(|e| redeem_onnx::Error::InvalidGraph(e.to_string()))?,
    );
    add_raw_node(
        &mut graph,
        "Reshape",
        "atom_hidden_shaped",
        vec!["atom_hidden_projected".into(), "atom_hidden_shape".into()],
        vec![],
    );
    append_atom_mask(
        &mut graph,
        metadata,
        "atom_hidden_shaped",
        "atom_mask",
        "atom_hidden_masked",
    )?;
    append_graph_message_loop(
        &mut graph,
        metadata,
        tensors,
        metadata.model.peptide.graph_layers,
        "adjacency",
        "atom_mask",
        "atom_hidden_masked",
        "atom_hidden_graph",
    )?;
    append_graph_to_residue_pooling(
        &mut graph,
        metadata,
        tensors,
        "atom_hidden_graph",
        "atom_mask",
        "raw_chemistry",
        "residue_chemistry",
    )?;
    graph.add_output(Value::new(
        "residue_chemistry",
        TensorElementType::Float32,
        Shape::from_dims([
            Dim::from("batch_atoms"),
            Dim::from(metadata.model.peptide.model_dim),
        ]),
    ));
    Ok(graph)
}

/// Reshape flattened residue chemistry `[B*L,D]` into the sequence contract `[B,L,D]`.
#[cfg(feature = "onnx-export")]
pub(crate) fn append_residue_sequence_reshape(
    graph: &mut OnnxGraph,
    metadata: &FoundationCheckpointMetadata,
    input: &str,
    output: &str,
) -> redeem_onnx::Result<()> {
    graph.add_initializer(
        TensorData::from_i64("residue_sequence.batch_index", &[], &[0])
            .map_err(|e| redeem_onnx::Error::InvalidGraph(e.to_string()))?,
    );
    graph.add_initializer(
        TensorData::from_i64("residue_sequence.length_index", &[], &[1])
            .map_err(|e| redeem_onnx::Error::InvalidGraph(e.to_string()))?,
    );
    graph.add_initializer(
        TensorData::from_i64(
            "residue_sequence.model_dim",
            &[1],
            &[metadata.model.peptide.model_dim as i64],
        )
        .map_err(|e| redeem_onnx::Error::InvalidGraph(e.to_string()))?,
    );
    graph.add_initializer(
        TensorData::from_i64("residue_sequence.unsqueeze_axes", &[1], &[0])
            .map_err(|e| redeem_onnx::Error::InvalidGraph(e.to_string()))?,
    );
    add_raw_node(
        graph,
        "Shape",
        "residue_sequence.input_shape",
        vec!["residue_ids".into()],
        vec![],
    );
    add_raw_node(
        graph,
        "Gather",
        "residue_sequence.batch_scalar",
        vec![
            "residue_sequence.input_shape".into(),
            "residue_sequence.batch_index".into(),
        ],
        vec![Attribute::int("axis", 0)],
    );
    add_raw_node(
        graph,
        "Gather",
        "residue_sequence.length_scalar",
        vec![
            "residue_sequence.input_shape".into(),
            "residue_sequence.length_index".into(),
        ],
        vec![Attribute::int("axis", 0)],
    );
    add_raw_node(
        graph,
        "Unsqueeze",
        "residue_sequence.batch",
        vec![
            "residue_sequence.batch_scalar".into(),
            "residue_sequence.unsqueeze_axes".into(),
        ],
        vec![],
    );
    add_raw_node(
        graph,
        "Unsqueeze",
        "residue_sequence.length",
        vec![
            "residue_sequence.length_scalar".into(),
            "residue_sequence.unsqueeze_axes".into(),
        ],
        vec![],
    );
    add_raw_node(
        graph,
        "Concat",
        "residue_sequence_shape",
        vec![
            "residue_sequence.batch".into(),
            "residue_sequence.length".into(),
            "residue_sequence.model_dim".into(),
        ],
        vec![Attribute::int("axis", 0)],
    );
    add_raw_node(
        graph,
        "Reshape",
        output,
        vec![input.to_string(), "residue_sequence_shape".to_string()],
        vec![],
    );
    Ok(())
}

/// Compose the atom-residue chemistry path with sequence identity and masking.
#[cfg(feature = "onnx-export")]
pub(crate) fn build_foundation_public_residue_encoder_graph(
    metadata: &FoundationCheckpointMetadata,
    tensors: &FoundationTensorTable,
) -> redeem_onnx::Result<OnnxGraph> {
    let chemistry = build_foundation_atom_residue_graph(metadata, tensors)?;
    let sequence = build_foundation_residue_embedding_graph(metadata, tensors)?;
    let mut graph = OnnxGraph::new("redeem_foundation_public_residue_encoder");
    for input in chemistry.inputs() {
        graph.add_input(&input.name, input.elem_type, input.shape.clone());
    }
    graph.add_input(
        "residue_ids",
        TensorElementType::Uint32,
        Shape::from_dims([Dim::from("batch"), Dim::from("sequence")]),
    );
    graph.add_input(
        "residue_mask",
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch"), Dim::from("sequence")]),
    );
    splice_encoder_graph(
        &mut graph,
        &chemistry,
        "atom_residue",
        HashMap::from([
            ("atom_features_flat".into(), "atom_features_flat".into()),
            ("adjacency".into(), "adjacency".into()),
            ("atom_mask".into(), "atom_mask".into()),
            ("raw_chemistry".into(), "raw_chemistry".into()),
        ]),
        HashMap::from([("residue_chemistry".into(), "residue_chemistry_flat".into())]),
    );
    append_residue_sequence_reshape(
        &mut graph,
        metadata,
        "residue_chemistry_flat",
        "residue_chemistry",
    )?;
    splice_encoder_graph(
        &mut graph,
        &sequence,
        "sequence_embedding",
        HashMap::from([
            ("residue_chemistry".into(), "residue_chemistry".into()),
            ("residue_ids".into(), "residue_ids".into()),
            ("residue_mask".into(), "residue_mask".into()),
        ]),
        HashMap::from([("residue_embeddings".into(), "residue_embeddings".into())]),
    );
    Ok(graph)
}

/// Compose public residue encoding with the contextual task and pair backbone.
#[cfg(feature = "onnx-export")]
pub(crate) fn build_foundation_attached_encoder_graph(
    metadata: &FoundationCheckpointMetadata,
    tensors: &FoundationTensorTable,
) -> redeem_onnx::Result<OnnxGraph> {
    let residue = build_foundation_public_residue_encoder_graph(metadata, tensors)?;
    let backbone = build_foundation_encoder_backbone_graph(metadata, tensors)?;
    let mut graph = OnnxGraph::new("redeem_foundation_attached_encoder");
    for input in residue.inputs() {
        graph.add_input(&input.name, input.elem_type, input.shape.clone());
    }
    for input in backbone.inputs() {
        if input.name != "residue_embeddings" {
            graph.add_input(&input.name, input.elem_type, input.shape.clone());
        }
    }
    splice_encoder_graph(
        &mut graph,
        &residue,
        "public_residue",
        HashMap::from([
            ("atom_features_flat".into(), "atom_features_flat".into()),
            ("adjacency".into(), "adjacency".into()),
            ("atom_mask".into(), "atom_mask".into()),
            ("raw_chemistry".into(), "raw_chemistry".into()),
            ("residue_ids".into(), "residue_ids".into()),
            ("residue_mask".into(), "residue_mask".into()),
        ]),
        HashMap::from([("residue_embeddings".into(), "residue_embeddings".into())]),
    );
    splice_encoder_graph(
        &mut graph,
        &backbone,
        "encoder_backbone",
        HashMap::from([("residue_embeddings".into(), "residue_embeddings".into())]),
        HashMap::from([
            ("normalized_hidden".into(), "normalized_hidden".into()),
            ("pair_state".into(), "pair_state".into()),
        ]),
    );
    Ok(graph)
}

/// Append the checkpoint-backed RT specialist to the normalized encoder task-token state.
#[cfg(feature = "onnx-export")]
pub(crate) fn append_rt_specialist_output(
    graph: &mut OnnxGraph,
    metadata: &FoundationCheckpointMetadata,
    tensors: &FoundationTensorTable,
    normalized_hidden: &str,
    rt_context: &str,
    output: &str,
) -> redeem_onnx::Result<()> {
    let fragment = build_foundation_rt_specialist_graph(metadata, tensors)?;
    splice_encoder_graph(
        graph,
        &fragment,
        "rt_specialist",
        HashMap::from([
            ("hidden".into(), normalized_hidden.into()),
            ("rt_context".into(), rt_context.into()),
        ]),
        HashMap::from([("rt".into(), output.into())]),
    );
    Ok(())
}

/// Append the checkpoint-backed mobility/CCS specialist at its native representation boundary.
#[cfg(feature = "onnx-export")]
pub(crate) fn append_ccs_specialist_output(
    graph: &mut OnnxGraph,
    metadata: &FoundationCheckpointMetadata,
    tensors: &FoundationTensorTable,
    ccs_embedding: &str,
    global_embedding: &str,
    residue_embeddings: &str,
    pair_embeddings: &str,
    residue_mask: &str,
    ccs_context: &str,
    output: &str,
) -> redeem_onnx::Result<()> {
    let fragment = build_foundation_ccs_specialist_graph(metadata, tensors)?;
    splice_encoder_graph(
        graph,
        &fragment,
        "ccs_specialist",
        HashMap::from([
            ("ccs_embedding".into(), ccs_embedding.into()),
            ("global_embedding".into(), global_embedding.into()),
            ("residue_embeddings".into(), residue_embeddings.into()),
            ("pair_embeddings".into(), pair_embeddings.into()),
            ("residue_mask".into(), residue_mask.into()),
            ("ccs_context".into(), ccs_context.into()),
        ]),
        HashMap::from([("ccs".into(), output.into())]),
    );
    Ok(())
}

/// Append the checkpoint-backed native MS2 composed path.
///
/// The composed fragment owns the post-encoder context projection, configured context and
/// fragment transformer stacks, base head, specialist blend gate, and final cleavage masking.
/// Callers provide the complete public input map so this helper cannot silently invent or
/// substitute an encoder boundary.
#[cfg(feature = "onnx-export")]
pub(crate) fn append_ms2_specialist_output(
    graph: &mut OnnxGraph,
    metadata: &FoundationCheckpointMetadata,
    tensors: &FoundationTensorTable,
    input_map: HashMap<String, String>,
    output: &str,
) -> redeem_onnx::Result<()> {
    let fragment = build_foundation_ms2_composed_graph(metadata, tensors)?;
    splice_encoder_graph(
        graph,
        &fragment,
        "ms2_composed",
        input_map,
        HashMap::from([("ms2".into(), output.into())]),
    );
    Ok(())
}

