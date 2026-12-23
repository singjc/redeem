//! ONNX export entry points for a loaded `redeem_foundation::Model`.

use crate::{
    build_foundation_forward_graph_from_tensors, export_foundation_forward_graph,
    native_checkpoint_export_name, EncoderExportBoundary, EncoderExportOutputs, ExportContext,
    ExportInitializers, ModelExport, TensorTable,
};
use redeem_foundation::{CheckpointMetadata, ExportManifest, Model, PeptideBackbone};
use redeem_onnx::{Error, ExportOptions, OnnxGraph, Result};
use std::collections::HashMap;
use std::path::Path;

fn metadata(model: &Model) -> CheckpointMetadata {
    CheckpointMetadata::new(
        model.config().clone(),
        model.target_normalization(),
        model.instrument_names().to_vec(),
    )
}

/// Export the model-owned forward boundary using the canonical model metadata.
///
/// Validates the model configuration before delegating to the explicit composition gate.
/// Until every checkpoint-backed encoder and specialist path is composable, that gate returns
/// a checked error rather than producing a graph with fake identities or placeholder weights.
pub fn export_forward_onnx(model: &Model, initializers: &ExportInitializers) -> Result<OnnxGraph> {
    let metadata = metadata(model);
    let manifest = ExportManifest::for_model(model.config());
    manifest
        .validate_against(&metadata)
        .map_err(|error| Error::InvalidGraph(error.to_string()))?;
    model.export_forward(ExportContext::new(&metadata, initializers))
}

/// Export RT, CCS, and MS2 from an explicit checkpoint tensor table.
///
/// Unlike the legacy initializer-only hook, this path owns the complete checkpoint-backed
/// graph contract. It is the deployment entry point for callers that load safetensors
/// independently of the native VarMap.
pub fn export_forward_onnx_with_tensors(model: &Model, tensors: &TensorTable) -> Result<OnnxGraph> {
    let metadata = metadata(model);
    model
        .export_manifest()
        .and_then(|manifest| manifest.validate_against(&metadata))
        .map_err(|error| Error::InvalidGraph(error.to_string()))?;
    if let Some(spec) = &model.config().peptide.instrument_context {
        let folded = tensors
            .with_folded_instrument_context(spec)
            .map_err(|error| Error::InvalidGraph(error.to_string()))?;
        return build_foundation_forward_graph_from_tensors(&metadata, &folded);
    }
    build_foundation_forward_graph_from_tensors(&metadata, tensors)
}

/// Export directly from the weights already owned by this model instance.
///
/// Native VarMap names carry the model-owned `peptide` and `encoder` scopes. The exporter
/// receives the same tensors under the checkpoint namespaces used by its graph builders,
/// with no aliases or synthetic values introduced.
pub fn export_forward_onnx_from_weights(model: &Model) -> Result<OnnxGraph> {
    let data = model
        .varmap()
        .data()
        .lock()
        .map_err(|_| Error::InvalidGraph("foundation VarMap lock poisoned".into()))?;
    let tensors = data
        .iter()
        .filter_map(|(name, variable)| {
            Some((
                native_checkpoint_export_name(name)?,
                variable.as_tensor().clone(),
            ))
        })
        .collect::<HashMap<_, _>>();
    drop(data);
    export_forward_onnx_with_tensors(model, &TensorTable::from_tensors(tensors))
}

/// Save the checkpoint-backed RT, CCS, and MS2 graph as an embedded-weight ONNX artifact.
pub fn save_forward_onnx_from_weights<P: AsRef<Path>>(model: &Model, path: P) -> Result<()> {
    export_forward_onnx_from_weights(model)?.save(path, ExportOptions::default())
}

/// Encoder boundary for an export context that describes exactly this model instance.
///
/// The full forward exporter still retains its explicit InvalidGraph gate until a graph-splice
/// implementation can consume this boundary and lower the checkpoint-backed encoder.
pub fn encoder_export_boundary(
    model: &Model,
    context: &ExportContext<'_>,
) -> Result<EncoderExportBoundary> {
    let metadata = context.metadata;
    if metadata.model != *model.config()
        || metadata.target_normalization != model.target_normalization()
        || metadata.instrument_names != model.instrument_names()
    {
        return Err(Error::InvalidGraph(
            "Foundation encoder export context does not match the model instance".into(),
        ));
    }
    let Some(boundary) = model.pair_encoder_export_boundary() else {
        return Err(Error::InvalidGraph(
            "Foundation encoder export boundary requires the production pair/task-token backbone"
                .into(),
        ));
    };
    let manifest = ExportManifest::for_model(model.config());
    let input_names: [String; 13] =
        manifest
            .input_names
            .try_into()
            .map_err(|names: Vec<String>| {
                Error::InvalidGraph(format!(
                    "Foundation export manifest has {} inputs, expected 13",
                    names.len()
                ))
            })?;
    Ok(EncoderExportBoundary {
        input_names,
        model_dim: boundary.model_dim,
        graph_hidden_dim: boundary.graph_hidden_dim,
        pair_dim: boundary.pair_dim,
        pair_ff_dim: boundary.pair_ff_dim,
        residue_ff_dim: boundary.residue_ff_dim,
        sequence_len: boundary.sequence_len,
        graph_layers: boundary.graph_layers,
        interaction_layers: boundary.interaction_layers,
        checkpoint_prefix: boundary.checkpoint_prefix.to_owned(),
    })
}

/// Insertion point for the exact checkpoint-backed encoder lowering.
///
/// Validates the checkpoint tensor namespace, then returns a checked error without mutating
/// the destination graph: the private GraphMessageLayer/PeptideTransformerBlock chain has no
/// exact lowering yet, and emitting a partial graph would risk missing or fake parameters.
pub fn emit_encoder_onnx(
    model: &Model,
    _graph: &mut OnnxGraph,
    context: &ExportContext<'_>,
    tensors: &TensorTable,
) -> Result<EncoderExportOutputs> {
    let _ = encoder_export_boundary(model, context)?;
    let Some(boundary) = model.pair_encoder_export_boundary() else {
        return Err(Error::InvalidGraph(
            "Foundation encoder graph emission requires the production pair/task-token backbone"
                .into(),
        ));
    };
    tensors
        .validate_encoder_namespace(&boundary)
        .map_err(|error| Error::InvalidGraph(error.to_string()))?;
    Err(Error::InvalidGraph(
        "Foundation encoder graph emission is blocked: the private GraphMessageLayer and PeptideTransformerBlock chain has no exact candle-onnx-export lowering yet; add the complete checkpoint-backed lowering here before emitting nodes".into(),
    ))
}

impl ModelExport for Model {
    fn export_forward(&self, context: ExportContext<'_>) -> Result<OnnxGraph> {
        let config = self.config();
        if config.peptide_backbone != PeptideBackbone::ResiduePairTaskTokens {
            return Err(Error::InvalidGraph(
                "Foundation ONNX export requires the pair-task-token peptide backbone".to_string(),
            ));
        }
        if !config.specialists.enabled
            || !config.specialists.rt
            || !config.specialists.ms2
            || !config.specialists.mobility_ccs
        {
            return Err(Error::InvalidGraph(
                "Foundation ONNX export requires RT, CCS, and MS2 specialists".to_string(),
            ));
        }
        if config.peptide.acquisition_invariant_ccs {
            // The graph would need the MS2-key attention mask and the acquisition-free RT/CCS
            // specialist context; refuse rather than export a model with different semantics.
            return Err(Error::InvalidGraph(
                "Foundation ONNX export does not implement peptide.acquisition_invariant_ccs yet"
                    .to_string(),
            ));
        }
        export_foundation_forward_graph(context)
    }
}
