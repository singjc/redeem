//! Opt-in ONNX export hooks for the version-neutral Foundation forward contract.
//!
//! The graph is assembled explicitly rather than tracing Candle execution. The hook keeps the
//! public model API unchanged while making the deployable tensor contract and checkpoint tensor
//! names inspectable in tests and downstream exporters.

use super::*;
use crate::{FoundationCheckpointMetadata, FoundationExportContext, FoundationExportInitializers};
use super::{chemistry::*, composed::*, context::*, heads::*, lowering::*, pair::*, tensor_table::*, transformer::*};

use redeem_onnx::graph::*;
use candle_core::{DType, Device, Tensor};
use redeem_onnx::{
    ops, Attribute, Dim, Node, OnnxGraph, Shape, TensorData, TensorElementType, Value,
};
use std::collections::HashMap;
use std::path::Path;

use crate::config::FoundationMs2OutputActivation;
use crate::FoundationExportManifest;

pub fn export_foundation_forward_graph(
    context: FoundationExportContext<'_>,
) -> redeem_onnx::Result<OnnxGraph> {
    context.build_forward_graph()
}

/// Export the explicit Foundation atom/context input boundary.
///
/// The returned graph contains only the stable input contract. Numerical slices such as the RT
/// Gemm and masked residual primitive remain separate hooks, so this function cannot imply
/// numerical parity by inserting zero-valued model parameters.
pub fn export_foundation_atom_input_graph(context: FoundationExportContext<'_>) -> OnnxGraph {
    context.build_atom_input_graph()
}

/// The complete chain is currently blocked at the native 13-input boundary: public atom/context
/// inputs -> chemistry atom projection and graph message passing -> residue pooling and sequence
/// embeddings -> pair initialization and pair-conditioned attention blocks -> RT/CCS/MS2 task
/// representations -> mobility/CCS transformer -> MS2 context and fragment transformers -> the
/// three specialist heads. The lowered MS2 residual/base-blend is no longer part of this blocker,
/// but the remaining exact checkpoint-backed slices are required before an artifact can be returned.
/// No identity, zero-weight, or placeholder substitution is permitted here.
///
/// Precise ownership/API blocker: `FoundationModel.peptide` owns the production backbone behind the
/// private `FoundationPeptideModel` enum, while `PairTaskPeptideModel.encoder` and its Candle
/// `GraphMessageLayer`/`PeptideTransformerBlock` fields are private. The existing specialist
/// builders accept already-produced tensors and checkpoint tables, not those native Candle layers,
/// and `candle_onnx_export` has no native Candle-module lowering or graph splice API. Connecting
/// them here without changing that ownership boundary would require reimplementing the encoder and
/// risking namespace, mask, shape, or operation-order drift, so the checked rejection is retained.
pub fn build_foundation_forward_graph(
    metadata: &FoundationCheckpointMetadata,
    _initializers: &FoundationExportInitializers,
) -> redeem_onnx::Result<OnnxGraph> {
    let specialists = &metadata.model.specialists;
    if specialists.ms2_residual_blend || specialists.ms2_fragment_tokens {
        let mut unsupported = Vec::new();
        if specialists.ms2_residual_blend {
            unsupported.push("MS2 residual/base-blend");
        }
        if specialists.ms2_fragment_tokens {
            unsupported.push("MS2 fragment-token");
        }
        return Err(redeem_onnx::Error::InvalidGraph(format!(
            "Foundation forward composition is blocked: the checkpoint configuration enables {} path(s), but those exact checkpoint-backed MS2 variants are not lowered; full 13-input RT/CCS/MS2 export remains disabled until they are lowered",
            unsupported.join(" and ")
        )));
    }
    Err(redeem_onnx::Error::InvalidGraph(
        "Foundation forward composition is blocked: the exact chain from the native 13-input boundary is not yet lowered: atom/context inputs -> chemistry atom projection and graph message passing -> residue pooling and sequence embeddings -> pair initialization and pair-conditioned attention -> RT/CCS/MS2 task representations -> mobility/CCS transformer -> MS2 context and fragment transformers -> RT, CCS, and MS2 heads. Private-layer/API blocker: FoundationModel.peptide owns a private FoundationPeptideModel, PairTaskPeptideModel.encoder owns private Candle GraphMessageLayer and PeptideTransformerBlock values, existing specialist builders accept only produced tensors, and candle_onnx_export has no native Candle-module lowering or graph-splice API. The lowered MS2 residual/base-blend is not the blocker; these checkpoint-backed encoder and specialist slices cannot be replaced with identities, zero weights, or placeholder initializers".to_string(),
    ))
}

/// Internal name of `instrument_present` after [`append_instrument_present_resolution`].
#[cfg(feature = "onnx-export")]
pub(crate) const INSTRUMENT_PRESENT_RESOLVED: &str = "instrument_present_resolved";

/// Native inference resolves a caller's instrument id through the structured context's
/// `inference_ids` alias and then re-encodes it with `set_context`, so a context that aliases to
/// id 0 (an untrained combination) runs as fully unknown, `instrument_present = 0`. The folded
/// tables already read the alias row; this masks the presence flag the same way:
/// `instrument_present_resolved = instrument_present * known[instrument_ids]` with
/// `known[i] = (alias(i) != 0)`.
#[cfg(feature = "onnx-export")]
pub(crate) fn append_instrument_present_resolution(
    graph: &mut OnnxGraph,
    metadata: &FoundationCheckpointMetadata,
) -> redeem_onnx::Result<()> {
    let vocab = metadata.model.peptide.instrument_vocab_size;
    let spec = metadata.model.peptide.instrument_context.as_ref();
    let known: Vec<f32> = (0..vocab as u32)
        .map(|id| {
            let alias = spec.map_or(id, |spec| spec.inference_id(id));
            if alias == 0 {
                0.0
            } else {
                1.0
            }
        })
        .collect();
    graph.add_initializer(
        TensorData::from_f32("instrument_present_resolve.known", &[vocab as i64], &known)
            .map_err(|e| redeem_onnx::Error::InvalidGraph(e.to_string()))?,
    );
    add_raw_node(
        graph,
        "Cast",
        "instrument_present_resolve.ids_i64",
        vec!["instrument_ids".into()],
        vec![Attribute::int("to", 7)],
    );
    add_raw_node(
        graph,
        "Gather",
        "instrument_present_resolve.gathered",
        vec![
            "instrument_present_resolve.known".into(),
            "instrument_present_resolve.ids_i64".into(),
        ],
        vec![Attribute::int("axis", 0)],
    );
    add_raw_node(
        graph,
        "Mul",
        INSTRUMENT_PRESENT_RESOLVED,
        vec![
            "instrument_present".into(),
            "instrument_present_resolve.gathered".into(),
        ],
        vec![],
    );
    Ok(())
}

/// [`splice_encoder_graph`] with fragment `instrument_present` inputs read from
/// [`INSTRUMENT_PRESENT_RESOLVED`].
#[cfg(feature = "onnx-export")]
pub(crate) fn splice_resolved_context(
    graph: &mut OnnxGraph,
    fragment: &OnnxGraph,
    prefix: &str,
    input_map: HashMap<String, String>,
    output_map: HashMap<String, String>,
) {
    let input_map = input_map
        .into_iter()
        .map(|(inner, outer)| {
            let outer = if outer == "instrument_present" {
                INSTRUMENT_PRESENT_RESOLVED.to_string()
            } else {
                outer
            };
            (inner, outer)
        })
        .collect();
    splice_encoder_graph(graph, fragment, prefix, input_map, output_map);
}

/// Build the complete checkpoint-backed forward graph from the native public input boundary.
///
/// This API is intentionally separate from `build_foundation_forward_graph`, whose historical
/// initializer-only contract cannot carry the production checkpoint table. The composed graph
/// uses real encoder and specialist tensors, derives all public-input masks and contexts, and
/// emits only the three deployment outputs.
#[cfg(feature = "onnx-export")]
pub fn build_foundation_forward_graph_from_tensors(
    metadata: &FoundationCheckpointMetadata,
    tensors: &FoundationTensorTable,
) -> redeem_onnx::Result<OnnxGraph> {
    let specialists = &metadata.model.specialists;
    if !specialists.enabled || !specialists.rt || !specialists.mobility_ccs || !specialists.ms2 {
        return Err(redeem_onnx::Error::InvalidGraph(
            "Foundation forward export requires RT, mobility/CCS, and MS2 specialists to be enabled".into(),
        ));
    }
    if specialists.ms2_fragment_tokens {
        return Err(redeem_onnx::Error::InvalidGraph(
            "Foundation forward export does not support MS2 fragment-token mode".into(),
        ));
    }
    if metadata.model.peptide.acquisition_invariant_ccs {
        // The graph implements neither the MS2-key attention mask nor the NCE/instrument-free
        // RT/CCS specialist context; refuse rather than diverge from native inference.
        return Err(redeem_onnx::Error::InvalidGraph(
            "Foundation forward export does not implement peptide.acquisition_invariant_ccs yet"
                .into(),
        ));
    }

    let mut graph = build_foundation_input_graph(metadata);
    append_instrument_present_resolution(&mut graph, metadata)?;
    let derived = build_foundation_derived_pair_inputs_graph(metadata)?;
    splice_resolved_context(
        &mut graph,
        &derived,
        "derived_inputs",
        derived
            .inputs()
            .iter()
            .map(|input| (input.name.clone(), input.name.clone()))
            .collect(),
        HashMap::from([
            (
                "token_aligned_chemistry".into(),
                "token_aligned_chemistry".into(),
            ),
            ("token_mask".into(), "token_mask".into()),
            ("pair_mask".into(), "pair_mask".into()),
            (
                "relative_pair_features".into(),
                "relative_pair_features".into(),
            ),
        ]),
    );

    let context = build_foundation_specialist_context_graph(metadata)?;
    splice_resolved_context(
        &mut graph,
        &context,
        "specialist_context",
        context
            .inputs()
            .iter()
            .map(|input| (input.name.clone(), input.name.clone()))
            .collect(),
        HashMap::from([
            ("rt_context".into(), "rt_context".into()),
            ("ccs_context".into(), "ccs_context".into()),
            ("ms2_scalar_context".into(), "ms2_scalar_context".into()),
            ("cleavage_mask".into(), "cleavage_mask".into()),
        ]),
    );

    append_atom_tensor_reshapes(
        &mut graph,
        metadata,
        "atom_features",
        "adjacency",
        "atom_mask",
        "atom_features_flat",
        "adjacency_flat",
        "atom_mask_flat",
    )?;

    let sequence = metadata.model.peptide.max_sequence_len;
    let features = metadata.model.peptide.atom_feature_dim;
    let tokens = sequence + 4;
    let token_chemistry = Value::new(
        "token_aligned_chemistry",
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch"), Dim::from("tokens"), Dim::from(features)]),
    );
    let residue_chemistry = add_named_slice_i64(
        &mut graph,
        &token_chemistry,
        &[4],
        &[tokens as i64],
        &[1],
        "residue_raw_chemistry",
        Shape::from_dims([
            Dim::from("batch"),
            Dim::from("sequence"),
            Dim::from(features),
        ]),
    );
    let raw_shape = "raw_chemistry_shape";
    graph.add_initializer(
        TensorData::from_i64(raw_shape, &[2], &[-1, features as i64])
            .map_err(|error| redeem_onnx::Error::InvalidGraph(error.to_string()))?,
    );
    add_raw_node(
        &mut graph,
        "Reshape",
        "raw_chemistry_flat",
        vec![residue_chemistry.name, raw_shape.into()],
        vec![],
    );

    let residue = build_foundation_public_residue_encoder_graph(metadata, tensors)?;
    splice_resolved_context(
        &mut graph,
        &residue,
        "public_residue",
        HashMap::from([
            ("atom_features_flat".into(), "atom_features_flat".into()),
            ("adjacency".into(), "adjacency_flat".into()),
            ("atom_mask".into(), "atom_mask_flat".into()),
            ("raw_chemistry".into(), "raw_chemistry_flat".into()),
            ("residue_ids".into(), "residue_ids".into()),
            ("residue_mask".into(), "residue_mask".into()),
        ]),
        HashMap::from([("residue_embeddings".into(), "residue_embeddings".into())]),
    );

    let backbone = build_foundation_encoder_backbone_graph(metadata, tensors)?;
    splice_resolved_context(
        &mut graph,
        &backbone,
        "encoder_backbone",
        HashMap::from([
            ("charge".into(), "charge".into()),
            ("charge_present".into(), "charge_present".into()),
            ("precursor_mz".into(), "precursor_mz".into()),
            ("precursor_mz_present".into(), "precursor_mz_present".into()),
            ("nce".into(), "nce".into()),
            ("nce_present".into(), "nce_present".into()),
            ("instrument_ids".into(), "instrument_ids".into()),
            ("instrument_present".into(), "instrument_present".into()),
            ("residue_embeddings".into(), "residue_embeddings".into()),
            (
                "relative_pair_chemistry".into(),
                "token_aligned_chemistry".into(),
            ),
            (
                "relative_pair_features".into(),
                "relative_pair_features".into(),
            ),
            ("token_mask".into(), "token_mask".into()),
            ("pair_mask".into(), "pair_mask".into()),
        ]),
        HashMap::from([
            (
                "contextual_task_tokens".into(),
                "contextual_task_tokens".into(),
            ),
            ("normalized_hidden".into(), "normalized_hidden".into()),
            ("pair_state".into(), "pair_state".into()),
        ]),
    );

    append_rt_specialist_output(
        &mut graph,
        metadata,
        tensors,
        "normalized_hidden",
        "rt_context",
        "rt",
    )?;

    let ccs = build_foundation_ccs_composed_graph(metadata, tensors)?;
    splice_resolved_context(
        &mut graph,
        &ccs,
        "ccs_composed",
        HashMap::from([
            (
                "contextual_task_tokens".into(),
                "contextual_task_tokens".into(),
            ),
            ("residue_embeddings".into(), "residue_embeddings".into()),
            (
                "relative_pair_chemistry".into(),
                "token_aligned_chemistry".into(),
            ),
            (
                "relative_pair_features".into(),
                "relative_pair_features".into(),
            ),
            ("token_mask".into(), "token_mask".into()),
            ("pair_mask".into(), "pair_mask".into()),
            ("ccs_context".into(), "ccs_context".into()),
        ]),
        HashMap::from([("ccs".into(), "ccs".into())]),
    );
    let ms2 = build_foundation_ms2_composed_graph(metadata, tensors)?;
    splice_resolved_context(
        &mut graph,
        &ms2,
        "ms2_composed",
        HashMap::from([
            (
                "contextual_task_tokens".into(),
                "contextual_task_tokens".into(),
            ),
            ("residue_embeddings".into(), "residue_embeddings".into()),
            (
                "relative_pair_chemistry".into(),
                "token_aligned_chemistry".into(),
            ),
            (
                "relative_pair_features".into(),
                "relative_pair_features".into(),
            ),
            ("token_mask".into(), "token_mask".into()),
            ("pair_mask".into(), "pair_mask".into()),
            ("residue_mask".into(), "residue_mask".into()),
            ("cleavage_mask".into(), "cleavage_mask".into()),
            ("instrument_ids".into(), "instrument_ids".into()),
            ("charge".into(), "charge".into()),
            ("charge_present".into(), "charge_present".into()),
            ("precursor_mz".into(), "precursor_mz".into()),
            ("precursor_mz_present".into(), "precursor_mz_present".into()),
            ("nce".into(), "nce".into()),
            ("nce_present".into(), "nce_present".into()),
        ]),
        HashMap::from([("ms2".into(), "ms2".into())]),
    );

    graph.add_output(Value::new(
        "rt",
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch"), Dim::from(1usize)]),
    ));
    graph.add_output(Value::new(
        "ccs",
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch"), Dim::from(1usize)]),
    ));
    graph.add_output(Value::new(
        "ms2",
        TensorElementType::Float32,
        Shape::from_dims([
            Dim::from("batch"),
            Dim::from("cleavage"),
            Dim::from(metadata.model.peptide.ms2_fragment_channels),
        ]),
    ));
    Ok(graph)
}

/// Builds the named input boundary for the Foundation forward graph.
pub fn build_foundation_input_graph(metadata: &FoundationCheckpointMetadata) -> OnnxGraph {
    let manifest = FoundationExportManifest::for_model(&metadata.model);
    let mut graph = OnnxGraph::new("redeem_foundation_forward");
    let batch = Dim::from("batch");
    let sequence = Dim::from("sequence");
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

/// Build the checkpoint-free preprocessing slice consumed by the native pair encoder.
///
/// The graph keeps the complete 13-input public boundary, but derives the pair inputs from the
/// three chemistry/mask tensors and `residue_mask`. No learned values are introduced. The fixed
/// relative features are emitted as an ONNX `Constant` using the same six-column construction as
/// `pair_encoder::relative_pair_features`.
pub fn build_foundation_derived_pair_inputs_graph(
    metadata: &FoundationCheckpointMetadata,
) -> redeem_onnx::Result<OnnxGraph> {
    let sequence = metadata.model.peptide.max_sequence_len;
    let features = metadata.model.peptide.atom_feature_dim;
    let tokens = sequence + 4;
    let mut graph = build_foundation_input_graph(metadata);
    let input = |name: &str, graph: &OnnxGraph| {
        graph
            .inputs()
            .iter()
            .find(|value| value.name == name)
            .cloned()
            .expect("public input exists")
    };
    let atom_features = input("atom_features", &graph);
    let atom_mask = input("atom_mask", &graph);
    let residue_mask = input("residue_mask", &graph);

    let chemistry_sum =
        ops::reduce_sum_axes(&mut graph, atom_features, &[2], false, "chemistry_sum")?;
    let denominator = ops::reduce_sum_axes(&mut graph, atom_mask, &[2], false, "chemistry_count")?;
    let one = graph.add_initializer_value(
        TensorData::from_f32("derived_one", &[], &[1.0])
            .map_err(|e| redeem_onnx::Error::InvalidGraph(e.to_string()))?,
    );
    let denominator = {
        add_raw_node(
            &mut graph,
            "Max",
            "chemistry_count_clamped",
            vec![denominator.name, one.name.clone()],
            vec![],
        );
        Value::new(
            "chemistry_count_clamped",
            TensorElementType::Float32,
            Shape::from_dims([Dim::from("batch"), Dim::from("sequence")]),
        )
    };
    let denominator =
        ops::unsqueeze_axes(&mut graph, denominator, &[2], "chemistry_count_expanded")?;
    let mean = ops::div(&mut graph, chemistry_sum, denominator, "mean_raw_chemistry")?;

    let residue_row = ops::slice_i64(
        &mut graph,
        residue_mask.clone(),
        &[0],
        &[1],
        Some(&[1]),
        Some(&[1]),
        "residue_mask_first",
    )?;
    let zero = graph.add_initializer_value(
        TensorData::from_f32("derived_zero", &[], &[0.0])
            .map_err(|e| redeem_onnx::Error::InvalidGraph(e.to_string()))?,
    );
    let residue_row_expanded = ops::unsqueeze_axes(
        &mut graph,
        residue_row.clone(),
        &[2],
        "residue_row_expanded",
    )?;
    let zero_row_scalar = ops::mul(
        &mut graph,
        residue_row_expanded,
        zero.clone(),
        "zero_task_row_scalar",
    )?;
    let feature_zeros = ops::constant(
        &mut graph,
        TensorData::from_f32(
            "derived_feature_zeros",
            &[features as i64],
            &vec![0.0; features],
        )
        .map_err(|e| redeem_onnx::Error::InvalidGraph(e.to_string()))?,
        "derived_feature_zeros",
    )?;
    let zero_row = ops::mul(&mut graph, zero_row_scalar, feature_zeros, "zero_task_row")?;
    let task_chemistry = ops::concat(
        &mut graph,
        &[
            zero_row.clone(),
            zero_row.clone(),
            zero_row.clone(),
            zero_row,
        ],
        1,
        "task_zero_chemistry",
    )?;
    let token_aligned_chemistry = ops::concat(
        &mut graph,
        &[task_chemistry, mean],
        1,
        "token_aligned_chemistry",
    )?;

    // Native pair encoding uses an all-ones mask for the four task rows. Use the residue row only
    // for its batch-shaped carrier, then erase its values before adding a scalar one so a padded
    // first residue cannot disable every specialist task token.
    let task_zero_row = ops::mul(&mut graph, residue_row, zero.clone(), "task_zero_row")?;
    let task_one_row = ops::add(&mut graph, task_zero_row, one, "task_one_row")?;
    let token_mask = ops::concat(
        &mut graph,
        &[
            task_one_row.clone(),
            task_one_row.clone(),
            task_one_row.clone(),
            task_one_row,
            residue_mask.clone(),
        ],
        1,
        "token_mask",
    )?;
    let left_mask = ops::unsqueeze_axes(&mut graph, token_mask.clone(), &[2], "pair_mask_left")?;
    let right_mask = ops::unsqueeze_axes(&mut graph, token_mask, &[1], "pair_mask_right")?;
    let pair_mask = ops::mul(&mut graph, left_mask, right_mask, "pair_mask")?;

    let denom = sequence.max(1) as f32;
    let mut relative_values = Vec::with_capacity(tokens * tokens * 6);
    for i in 0..tokens {
        for j in 0..tokens {
            let ir = i >= 4;
            let jr = j >= 4;
            let ip = if ir { (i - 4) as f32 } else { 0.0 };
            let jp = if jr { (j - 4) as f32 } else { 0.0 };
            let signed = if ir && jr { (jp - ip) / denom } else { 0.0 };
            relative_values.extend_from_slice(&[
                signed,
                signed.abs(),
                ip / denom,
                jp / denom,
                (i == j) as u8 as f32,
                (ir && jr) as u8 as f32,
            ]);
        }
    }
    let relative_full = ops::constant(
        &mut graph,
        TensorData::from_f32(
            "relative_pair_features_full",
            &[1, tokens as i64, tokens as i64, 6],
            &relative_values,
        )
        .map_err(|e| redeem_onnx::Error::InvalidGraph(e.to_string()))?,
        "relative_pair_features_full",
    )?;
    graph.add_initializer(
        TensorData::from_i64("relative.sequence_index", &[], &[1])
            .map_err(|e| redeem_onnx::Error::InvalidGraph(e.to_string()))?,
    );
    graph.add_initializer(
        TensorData::from_i64("relative.task_count", &[], &[4])
            .map_err(|e| redeem_onnx::Error::InvalidGraph(e.to_string()))?,
    );
    graph.add_initializer(
        TensorData::from_i64("relative.starts", &[2], &[0, 0])
            .map_err(|e| redeem_onnx::Error::InvalidGraph(e.to_string()))?,
    );
    graph.add_initializer(
        TensorData::from_i64("relative.axes", &[2], &[1, 2])
            .map_err(|e| redeem_onnx::Error::InvalidGraph(e.to_string()))?,
    );
    graph.add_initializer(
        TensorData::from_i64("relative.steps", &[2], &[1, 1])
            .map_err(|e| redeem_onnx::Error::InvalidGraph(e.to_string()))?,
    );
    graph.add_initializer(
        TensorData::from_i64("relative.unsqueeze_axes", &[1], &[0])
            .map_err(|e| redeem_onnx::Error::InvalidGraph(e.to_string()))?,
    );
    add_raw_node(
        &mut graph,
        "Shape",
        "relative.residue_mask_shape",
        vec![residue_mask.name.clone()],
        vec![],
    );
    add_raw_node(
        &mut graph,
        "Gather",
        "relative.sequence_scalar",
        vec![
            "relative.residue_mask_shape".into(),
            "relative.sequence_index".into(),
        ],
        vec![Attribute::int("axis", 0)],
    );
    add_raw_node(
        &mut graph,
        "Add",
        "relative.token_scalar",
        vec![
            "relative.sequence_scalar".into(),
            "relative.task_count".into(),
        ],
        vec![],
    );
    add_raw_node(
        &mut graph,
        "Unsqueeze",
        "relative.token_end",
        vec![
            "relative.token_scalar".into(),
            "relative.unsqueeze_axes".into(),
        ],
        vec![],
    );
    add_raw_node(
        &mut graph,
        "Concat",
        "relative.token_ends",
        vec!["relative.token_end".into(), "relative.token_end".into()],
        vec![Attribute::int("axis", 0)],
    );
    let relative = Value::new(
        "relative_pair_features",
        TensorElementType::Float32,
        Shape::from_dims([
            Dim::from(1usize),
            Dim::from("tokens"),
            Dim::from("tokens"),
            Dim::from(6usize),
        ]),
    );
    add_raw_node(
        &mut graph,
        "Slice",
        "relative_pair_features",
        vec![
            relative_full.name,
            "relative.starts".into(),
            "relative.token_ends".into(),
            "relative.axes".into(),
            "relative.steps".into(),
        ],
        vec![],
    );

    graph.add_output(Value::new(
        token_aligned_chemistry.name,
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch"), Dim::from("tokens"), Dim::from(features)]),
    ));
    graph.add_output(Value::new(
        "token_mask",
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch"), Dim::from("tokens")]),
    ));
    graph.add_output(Value::new(
        pair_mask.name,
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch"), Dim::from("tokens"), Dim::from("tokens")]),
    ));
    graph.add_output(Value::new(
        relative.name,
        TensorElementType::Float32,
        Shape::from_dims([
            Dim::from(1usize),
            Dim::from("tokens"),
            Dim::from("tokens"),
            Dim::from(6usize),
        ]),
    ));
    Ok(graph)
}

/// Build the checkpoint-free public-input context bridge used by the three specialist paths.
///
/// The native specialists share the six-element scalar context in the order
/// `[charge / 6, charge_present, precursor_mz / 2000, precursor_mz_present,
/// nce / 50, nce_present]`. MS2 additionally consumes the separately gathered instrument
/// embedding, so this graph exposes the same six scalar values for that path rather than
/// inventing a second context convention. Cleavage validity is derived from adjacent residue
/// mask rows, matching the native `L - 1` cleavage contract.
pub fn build_foundation_specialist_context_graph(
    metadata: &FoundationCheckpointMetadata,
) -> redeem_onnx::Result<OnnxGraph> {
    let sequence = metadata.model.peptide.max_sequence_len;
    if sequence < 2 {
        return Err(redeem_onnx::Error::InvalidGraph(
            "specialist context bridge requires at least two residues".into(),
        ));
    }

    let mut graph = build_foundation_input_graph(metadata);
    let input = |name: &str, graph: &OnnxGraph| {
        graph
            .inputs()
            .iter()
            .find(|value| value.name == name)
            .cloned()
            .expect("public input exists")
    };
    let charge = input("charge", &graph);
    let charge_present = input("charge_present", &graph);
    let precursor_mz = input("precursor_mz", &graph);
    let precursor_mz_present = input("precursor_mz_present", &graph);
    let nce = input("nce", &graph);
    let nce_present = input("nce_present", &graph);
    let residue_mask = input("residue_mask", &graph);

    for (name, value) in [
        ("context_scale_charge", 6.0),
        ("context_scale_mz", 2000.0),
        ("context_scale_nce", 50.0),
    ] {
        graph.add_initializer(
            TensorData::from_f32(name, &[], &[value])
                .map_err(|error| redeem_onnx::Error::InvalidGraph(error.to_string()))?,
        );
    }

    let charge = ops::div(
        &mut graph,
        charge,
        "context_scale_charge",
        "context_charge_scaled",
    )?;
    let mz = ops::div(
        &mut graph,
        precursor_mz,
        "context_scale_mz",
        "context_mz_scaled",
    )?;
    let nce = ops::div(&mut graph, nce, "context_scale_nce", "context_nce_scaled")?;
    let charge = ops::unsqueeze_axes(&mut graph, charge, &[1], "context_charge_2d")?;
    let charge_present = ops::unsqueeze_axes(
        &mut graph,
        charge_present,
        &[1],
        "context_charge_present_2d",
    )?;
    let mz = ops::unsqueeze_axes(&mut graph, mz, &[1], "context_mz_2d")?;
    let mz_present = ops::unsqueeze_axes(
        &mut graph,
        precursor_mz_present,
        &[1],
        "context_mz_present_2d",
    )?;
    let nce = ops::unsqueeze_axes(&mut graph, nce, &[1], "context_nce_2d")?;
    let nce_present = ops::unsqueeze_axes(&mut graph, nce_present, &[1], "context_nce_present_2d")?;
    let context = ops::concat(
        &mut graph,
        &[charge, charge_present, mz, mz_present, nce, nce_present],
        1,
        "specialist_scalar_context",
    )?;

    // Derive Slice ends from the runtime residue-mask shape. Keeping these ends symbolic is
    // required for short peptides and mixed batch-max padding, where the configured checkpoint
    // maximum is only an upper bound.
    graph.add_initializer(
        TensorData::from_i64("cleavage.shape_axis", &[], &[1])
            .map_err(|error| redeem_onnx::Error::InvalidGraph(error.to_string()))?,
    );
    graph.add_initializer(
        TensorData::from_i64("cleavage.one", &[1], &[1])
            .map_err(|error| redeem_onnx::Error::InvalidGraph(error.to_string()))?,
    );
    graph.add_initializer(
        TensorData::from_i64("cleavage.starts_left", &[1], &[0])
            .map_err(|error| redeem_onnx::Error::InvalidGraph(error.to_string()))?,
    );
    graph.add_initializer(
        TensorData::from_i64("cleavage.starts_right", &[1], &[1])
            .map_err(|error| redeem_onnx::Error::InvalidGraph(error.to_string()))?,
    );
    graph.add_initializer(
        TensorData::from_i64("cleavage.axes", &[1], &[1])
            .map_err(|error| redeem_onnx::Error::InvalidGraph(error.to_string()))?,
    );
    graph.add_initializer(
        TensorData::from_i64("cleavage.steps", &[1], &[1])
            .map_err(|error| redeem_onnx::Error::InvalidGraph(error.to_string()))?,
    );
    graph.add_initializer(
        TensorData::from_i64("cleavage.unsqueeze_axes", &[1], &[0])
            .map_err(|error| redeem_onnx::Error::InvalidGraph(error.to_string()))?,
    );
    add_raw_node(
        &mut graph,
        "Shape",
        "cleavage.residue_mask_shape",
        vec![residue_mask.name.clone()],
        vec![],
    );
    add_raw_node(
        &mut graph,
        "Gather",
        "cleavage.sequence_scalar",
        vec![
            "cleavage.residue_mask_shape".into(),
            "cleavage.shape_axis".into(),
        ],
        vec![Attribute::int("axis", 0)],
    );
    add_raw_node(
        &mut graph,
        "Unsqueeze",
        "cleavage.sequence_end",
        vec![
            "cleavage.sequence_scalar".into(),
            "cleavage.unsqueeze_axes".into(),
        ],
        vec![],
    );
    add_raw_node(
        &mut graph,
        "Sub",
        "cleavage.left_end",
        vec!["cleavage.sequence_end".into(), "cleavage.one".into()],
        vec![],
    );
    add_raw_node(
        &mut graph,
        "Slice",
        "cleavage_left_mask",
        vec![
            residue_mask.name.clone(),
            "cleavage.starts_left".into(),
            "cleavage.left_end".into(),
            "cleavage.axes".into(),
            "cleavage.steps".into(),
        ],
        vec![],
    );
    add_raw_node(
        &mut graph,
        "Slice",
        "cleavage_right_mask",
        vec![
            residue_mask.name,
            "cleavage.starts_right".into(),
            "cleavage.sequence_end".into(),
            "cleavage.axes".into(),
            "cleavage.steps".into(),
        ],
        vec![],
    );
    let left_mask = Value::new(
        "cleavage_left_mask",
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch"), Dim::from("cleavage")]),
    );
    let right_mask = Value::new(
        "cleavage_right_mask",
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch"), Dim::from("cleavage")]),
    );
    let cleavage_mask = ops::mul(&mut graph, left_mask, right_mask, "cleavage_mask")?;

    for name in ["rt_context", "ccs_context", "ms2_scalar_context"] {
        graph.add_output(Value::new(
            name,
            TensorElementType::Float32,
            Shape::from_dims([Dim::from("batch"), Dim::from(6usize)]),
        ));
    }
    graph.add_output(Value::new(
        cleavage_mask.name,
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch"), Dim::from("cleavage")]),
    ));
    let ccs_alias_node = graph.unique_name("context_alias_ccs");
    graph.add_node(Node::new(
        ccs_alias_node,
        "Identity",
        vec![context.name.clone()],
        vec!["ccs_context".into()],
    ));
    let ms2_alias_node = graph.unique_name("context_alias_ms2");
    graph.add_node(Node::new(
        ms2_alias_node,
        "Identity",
        vec![context.name.clone()],
        vec!["ms2_scalar_context".into()],
    ));
    let rt_alias_node = graph.unique_name("context_alias_rt");
    if metadata.model.peptide.charge_invariant_rt {
        // Charge-invariant RT consumes the all-absent context, matching the native specialist's
        // `zeros_like`. Only the tensor shape is read, so RT has no data dependence on the
        // context inputs (unlike `context * 0`, which would also propagate NaN/Inf).
        let shape_node = graph.unique_name("context_rt_shape");
        graph.add_node(Node::new(
            shape_node,
            "Shape",
            vec!["specialist_scalar_context".into()],
            vec!["rt_context_shape".into()],
        ));
        graph.add_node(Node::new(
            rt_alias_node,
            "ConstantOfShape",
            vec!["rt_context_shape".into()],
            vec!["rt_context".into()],
        ));
    } else {
        graph.add_node(Node::new(
            rt_alias_node,
            "Identity",
            vec!["specialist_scalar_context".into()],
            vec!["rt_context".into()],
        ));
    }
    Ok(graph)
}

/// Build the checkpoint-backed contextual task-token slice over the native 13-input boundary.
pub fn build_foundation_contextual_task_tokens_graph(
    metadata: &FoundationCheckpointMetadata,
    tensors: &FoundationTensorTable,
) -> redeem_onnx::Result<OnnxGraph> {
    let model_dim = metadata.model.peptide.model_dim;
    let instrument_vocab = metadata.model.peptide.instrument_vocab_size;
    let instrument_dim = 32usize;
    let mut graph = build_foundation_input_graph(metadata);
    for (name, shape) in [
        ("task.embedding", vec![4, model_dim]),
        ("task.ccs_context", vec![model_dim, 6]),
        ("task.ccs_context.bias", vec![model_dim]),
        (
            "task.ms2_instrument_embedding",
            vec![instrument_vocab, instrument_dim],
        ),
        ("task.ms2_context", vec![model_dim, instrument_dim + 5]),
        ("task.ms2_context.bias", vec![model_dim]),
    ] {
        let tensor = tensors
            .tensor(name)
            .map_err(|error| redeem_onnx::Error::InvalidGraph(error.to_string()))?;
        let expected = shape.iter().map(|v| *v as usize).collect::<Vec<_>>();
        if tensor.dims() != expected.as_slice() {
            return Err(redeem_onnx::Error::InvalidGraph(format!(
                "{name} has shape {:?}, expected {shape:?}",
                tensor.dims()
            )));
        }
        graph.add_initializer(
            tensors
                .initializer(name, name)
                .map_err(|error| redeem_onnx::Error::InvalidGraph(error.to_string()))?,
        );
    }
    graph.add_initializer(TensorData::from_i64("task.ids", &[4], &[0, 1, 2, 3])?);
    for (name, value) in [
        ("scale.charge", 6.0),
        ("scale.mz", 1000.0),
        ("scale.mass", 3000.0),
        ("scale.nce", 100.0),
    ] {
        graph.add_initializer(TensorData::from_f32(name, &[], &[value])?);
    }
    let batch = Dim::from("batch");
    let scalar = Shape::from_dims([batch.clone()]);
    let charge = Value::new("charge", TensorElementType::Float32, scalar.clone());
    let charge_present = Value::new("charge_present", TensorElementType::Float32, scalar.clone());
    let precursor_mz = Value::new("precursor_mz", TensorElementType::Float32, scalar.clone());
    let precursor_mz_present = Value::new(
        "precursor_mz_present",
        TensorElementType::Float32,
        scalar.clone(),
    );
    let nce = Value::new("nce", TensorElementType::Float32, scalar.clone());
    let nce_present = Value::new("nce_present", TensorElementType::Float32, scalar.clone());
    let instrument_ids = Value::new("instrument_ids", TensorElementType::Uint32, scalar.clone());
    let instrument_present = Value::new(
        "instrument_present",
        TensorElementType::Float32,
        scalar.clone(),
    );

    let task_tokens = ops::gather(
        &mut graph,
        "task.embedding",
        "task.ids",
        0,
        "task_tokens_unbatched",
    )?;
    let task_tokens = ops::unsqueeze_axes(&mut graph, task_tokens, &[0], "task_tokens_single")?;
    let batch_shape = ops::shape(&mut graph, charge.clone(), "batch_shape")?;
    let four = ops::constant(
        &mut graph,
        TensorData::from_i64("task_count", &[1], &[4])?,
        "task_count",
    )?;
    let model_width = ops::constant(
        &mut graph,
        TensorData::from_i64("model_width", &[1], &[model_dim as i64])?,
        "model_width",
    )?;
    let task_shape = ops::concat(
        &mut graph,
        &[batch_shape, four, model_width],
        0,
        "task_shape",
    )?;
    let task_tokens = {
        let output = Value::new("task_tokens", TensorElementType::Float32, Shape::unknown());
        let node_name = graph.unique_name("expand");
        graph.add_node(Node::new(
            node_name,
            "Expand",
            vec![task_tokens.name, task_shape.name],
            vec![output.name.clone()],
        ));
        output
    };

    let known_charge = ops::mul(&mut graph, charge, charge_present.clone(), "known_charge")?;
    let known_mz = ops::mul(
        &mut graph,
        precursor_mz,
        precursor_mz_present.clone(),
        "known_mz",
    )?;
    let physical_present = ops::mul(
        &mut graph,
        charge_present.clone(),
        precursor_mz_present.clone(),
        "physical_present",
    )?;
    let charge_mz = ops::mul(
        &mut graph,
        known_charge.clone(),
        known_mz.clone(),
        "charge_mz",
    )?;
    let neutral_mass = ops::mul(
        &mut graph,
        charge_mz,
        physical_present.clone(),
        "neutral_mass",
    )?;
    let charge_scaled = ops::div(&mut graph, known_charge, "scale.charge", "charge_scaled")?;
    let mz_scaled = ops::div(&mut graph, known_mz, "scale.mz", "mz_scaled")?;
    let mass_scaled = ops::div(&mut graph, neutral_mass, "scale.mass", "mass_scaled")?;
    let charge_scaled_2d =
        ops::unsqueeze_axes(&mut graph, charge_scaled.clone(), &[1], "charge_scaled_2d")?;
    let charge_present_2d = ops::unsqueeze_axes(
        &mut graph,
        charge_present.clone(),
        &[1],
        "charge_present_2d",
    )?;
    let mz_scaled_2d = ops::unsqueeze_axes(&mut graph, mz_scaled, &[1], "mz_scaled_2d")?;
    let mz_present_2d =
        ops::unsqueeze_axes(&mut graph, precursor_mz_present, &[1], "mz_present_2d")?;
    let mass_scaled_2d = ops::unsqueeze_axes(&mut graph, mass_scaled, &[1], "mass_scaled_2d")?;
    let physical_present_2d =
        ops::unsqueeze_axes(&mut graph, physical_present, &[1], "physical_present_2d")?;
    let ccs_features = ops::concat(
        &mut graph,
        &[
            charge_scaled_2d,
            charge_present_2d,
            mz_scaled_2d,
            mz_present_2d,
            mass_scaled_2d,
            physical_present_2d,
        ],
        1,
        "ccs_features",
    )?;
    let ccs_context = ops::linear(
        &mut graph,
        ccs_features,
        "task.ccs_context",
        Some("task.ccs_context.bias"),
        "ccs_context_2d",
    )?;
    let ccs_context = ops::unsqueeze_axes(&mut graph, ccs_context, &[1], "ccs_context")?;

    let instrument_indices = ops::cast(
        &mut graph,
        instrument_ids,
        TensorElementType::Int64,
        "instrument_ids_i64",
    )?;
    let instrument_embedding = ops::gather(
        &mut graph,
        "task.ms2_instrument_embedding",
        instrument_indices,
        0,
        "instrument_embedding",
    )?;
    let nce_scaled = ops::div(&mut graph, nce, "scale.nce", "nce_scaled")?;
    let ms2_charge_scaled =
        ops::unsqueeze_axes(&mut graph, charge_scaled, &[1], "ms2_charge_scaled")?;
    let ms2_charge_present =
        ops::unsqueeze_axes(&mut graph, charge_present, &[1], "ms2_charge_present")?;
    let nce_scaled_2d = ops::unsqueeze_axes(&mut graph, nce_scaled, &[1], "nce_scaled_2d")?;
    let nce_present_2d = ops::unsqueeze_axes(&mut graph, nce_present, &[1], "nce_present_2d")?;
    let instrument_present_2d = ops::unsqueeze_axes(
        &mut graph,
        instrument_present,
        &[1],
        "instrument_present_2d",
    )?;
    let ms2_features = ops::concat(
        &mut graph,
        &[
            instrument_embedding,
            ms2_charge_scaled,
            ms2_charge_present,
            nce_scaled_2d,
            nce_present_2d,
            instrument_present_2d,
        ],
        1,
        "ms2_features",
    )?;
    let ms2_context = ops::linear(
        &mut graph,
        ms2_features,
        "task.ms2_context",
        Some("task.ms2_context.bias"),
        "ms2_context_2d",
    )?;
    let ms2_context = ops::unsqueeze_axes(&mut graph, ms2_context, &[1], "ms2_context")?;

    let rt = ops::slice_i64(
        &mut graph,
        task_tokens.clone(),
        &[0],
        &[1],
        Some(&[1]),
        None,
        "rt_task",
    )?;
    let ccs_task = ops::slice_i64(
        &mut graph,
        task_tokens.clone(),
        &[1],
        &[2],
        Some(&[1]),
        None,
        "ccs_task",
    )?;
    let ccs = ops::add(&mut graph, ccs_task, ccs_context, "ccs_task_contextual")?;
    let ms2_task = ops::slice_i64(
        &mut graph,
        task_tokens.clone(),
        &[2],
        &[3],
        Some(&[1]),
        None,
        "ms2_task",
    )?;
    let ms2 = ops::add(&mut graph, ms2_task, ms2_context, "ms2_task_contextual")?;
    let global = ops::slice_i64(
        &mut graph,
        task_tokens,
        &[3],
        &[4],
        Some(&[1]),
        None,
        "global_task",
    )?;
    let contextual_task_tokens = ops::concat(
        &mut graph,
        &[rt, ccs, ms2, global],
        1,
        "contextual_task_tokens",
    )?;
    graph.add_output(Value::new(
        "contextual_task_tokens",
        TensorElementType::Float32,
        Shape::from_dims([Dim::from("batch"), Dim::from(4usize), Dim::from(model_dim)]),
    ));
    Ok(graph)
}

