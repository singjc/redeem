//! Opt-in ONNX export hooks for the version-neutral Foundation forward contract.
//!
//! The graph is assembled explicitly rather than tracing Candle execution. The hook keeps the
//! public model API unchanged while making the deployable tensor contract and checkpoint tensor
//! names inspectable in tests and downstream exporters.

use crate::{CheckpointMetadata, FoundationExportContext, FoundationExportInitializers};
use candle_core::{DType, Device, Tensor};
use redeem_onnx::graph::*;
use redeem_onnx::{
    ops, Attribute, Dim, Node, OnnxGraph, Shape, TensorData, TensorElementType, Value,
};
use std::collections::HashMap;
use std::path::Path;

use crate::config::Ms2OutputActivation;
use crate::FoundationExportManifest;

use super::*;
use super::{
    chemistry::*, composed::*, context::*, forward::*, heads::*, lowering::*, pair::*,
    transformer::*,
};

pub(crate) const FOUNDATION_PAIR_FF_DIM: usize = 512;
/// Number of pair interaction blocks the ONNX interaction chain composes.
pub(crate) const FOUNDATION_EXPORT_INTERACTION_LAYERS: usize = 2;

/// Named checkpoint tensors independent of Candle's `VarBuilder` namespace API.
///
/// Checkpoint names are kept opaque so each model revision can provide the names it needs without
/// making the ONNX exporter enumerate or depend on `VarBuilder` internals.
#[derive(Debug, Clone)]
pub struct FoundationTensorTable {
    inner: redeem_onnx::TensorTable,
}

/// Model-owned contract for the private production encoder.
///
/// This is deliberately a boundary, not a second implementation of the encoder. The model fills
/// it from its native encoder configuration so an exporter can splice a future lowering at the
/// exact 13-input boundary without guessing dimensions or checkpoint namespaces.
///
/// This metadata boundary is not graph emission. The smallest safe follow-up hook is a method
/// owned by the native encoder that emits its checkpoint-backed nodes and returns the resulting
/// tensor handles to the exporter. Until that hook exists, the exporter must reject composition
/// rather than duplicate the private Candle layers or substitute identity/zero tensors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FoundationEncoderExportBoundary {
    pub input_names: [String; 13],
    pub model_dim: usize,
    pub graph_hidden_dim: usize,
    pub pair_dim: usize,
    pub pair_ff_dim: usize,
    pub residue_ff_dim: usize,
    pub sequence_len: usize,
    pub graph_layers: usize,
    pub interaction_layers: usize,
    pub checkpoint_prefix: String,
}

/// Named values returned by the model-owned encoder lowering.
///
/// Keeping these handles explicit prevents callers from guessing intermediate names when the
/// private encoder is spliced into the 13-input forward graph.
#[cfg(feature = "onnx-export")]
#[derive(Debug, Clone)]
pub(crate) struct FoundationEncoderExportOutputs {
    pub(crate) normalized_hidden: Value,
    pub(crate) pair_state: Value,
    pub(crate) token_mask: Value,
}

/// Map a native `Model` VarMap/checkpoint name to the exporter namespace.
///
/// Returns `None` for tensors outside the `peptide` scope (e.g. inverse or alignment heads).
pub(crate) fn native_checkpoint_export_name(name: &str) -> Option<String> {
    let export_name = name
        .strip_prefix("peptide.encoder.")
        .or_else(|| name.strip_prefix("peptide."))?;
    let export_name = if export_name.starts_with("task.")
        || export_name == "specialists.ms2.instrument_embedding.weight"
    {
        export_name.strip_suffix(".weight").unwrap_or(export_name)
    } else {
        export_name
    };
    Some(export_name.to_owned())
}

impl FoundationTensorTable {
    /// Load a safetensors file. Native checkpoint names (`peptide.encoder.*`, `peptide.*`) are
    /// converted to exporter names; tensors already using exporter names are kept as-is.
    pub fn from_safetensors(path: impl AsRef<Path>, device: &Device) -> candle_core::Result<Self> {
        Ok(Self::from_native_or_export_tensors(
            candle_core::safetensors::load(path, device)?,
        ))
    }

    /// Accept native checkpoint names or exporter names; native names win on collision.
    pub fn from_native_or_export_tensors(tensors: HashMap<String, Tensor>) -> Self {
        let mut native = HashMap::new();
        let mut export = HashMap::new();
        for (name, tensor) in tensors {
            match native_checkpoint_export_name(&name) {
                Some(export_name) => {
                    native.insert(export_name, tensor);
                }
                None => {
                    export.insert(name, tensor);
                }
            }
        }
        export.extend(native);
        Self::from_tensors(export)
    }

    pub fn from_tensors(tensors: HashMap<String, Tensor>) -> Self {
        Self {
            inner: redeem_onnx::TensorTable::from_tensors(tensors),
        }
    }

    /// Fold factorized structured instrument-context tables into the plain embedding tables the
    /// graph builders read (see [`crate::layers::fold_instrument_context_tensors`]).
    pub fn with_folded_instrument_context(
        &self,
        spec: &crate::acquisition_context::FoundationInstrumentContextSpec,
    ) -> candle_core::Result<Self> {
        let mut tensors = self.inner.cloned_tensors();
        crate::layers::fold_instrument_context_tensors(&mut tensors, spec, true)?;
        Ok(Self::from_tensors(tensors))
    }

    pub(crate) fn tensors_mut(&mut self) -> &mut HashMap<String, Tensor> {
        // Keep test and Foundation-specific checkpoint augmentation local to this wrapper.
        // The architecture-agnostic storage remains owned by redeem-onnx::TensorTable.
        self.inner.tensors_mut()
    }
    pub fn tensor(&self, name: &str) -> candle_core::Result<&Tensor> {
        self.inner.tensor(name).map_err(|_| {
            candle_core::Error::Msg(format!("missing Foundation checkpoint tensor `{name}`"))
        })
    }

    pub fn initializer(
        &self,
        checkpoint_name: &str,
        initializer_name: &str,
    ) -> candle_core::Result<TensorData> {
        self.tensor(checkpoint_name)?;
        self.inner.initializer(checkpoint_name, initializer_name)
    }

    /// Validate the complete namespace and dimensions required by the native pair encoder boundary.
    ///
    /// This intentionally does not infer aliases or synthesize parameters. It is used before any
    /// graph mutation so unsupported or incomplete checkpoints fail closed.
    pub(crate) fn validate_encoder_namespace(
        &self,
        boundary: &crate::pair_encoder::PairEncoderExportBoundary,
    ) -> candle_core::Result<()> {
        let prefix = if boundary.checkpoint_prefix.is_empty() {
            "chemistry"
        } else {
            boundary.checkpoint_prefix
        };
        let required = format!("{prefix}.graph");
        if !self
            .inner
            .cloned_tensors()
            .keys()
            .any(|name| name.starts_with(&required))
        {
            return Err(candle_core::Error::Msg(format!(
                "missing Foundation encoder checkpoint namespace `{required}`"
            )));
        }
        for layer in 0..boundary.graph_layers {
            let layer_prefix = format!("{prefix}.graph.{layer}");
            for (suffix, expected) in [
                (
                    "self.weight",
                    vec![boundary.graph_hidden_dim, boundary.graph_hidden_dim],
                ),
                ("self.bias", vec![boundary.graph_hidden_dim]),
                (
                    "neighbor.weight",
                    vec![boundary.graph_hidden_dim, boundary.graph_hidden_dim],
                ),
                ("neighbor.bias", vec![boundary.graph_hidden_dim]),
                (
                    "output.weight",
                    vec![boundary.graph_hidden_dim, boundary.graph_hidden_dim],
                ),
                ("output.bias", vec![boundary.graph_hidden_dim]),
                ("norm.weight", vec![boundary.graph_hidden_dim]),
                ("norm.bias", vec![boundary.graph_hidden_dim]),
            ] {
                let name = format!("{layer_prefix}.{suffix}");
                let tensor = self.tensor(&name)?;
                if tensor.dims() != expected.as_slice() {
                    return Err(candle_core::Error::Msg(format!(
                        "Foundation encoder tensor `{name}` has shape {:?}, expected {expected:?}",
                        tensor.dims()
                    )));
                }
            }
        }

        // Validate the private residue-pair chain as well.  This is intentionally performed
        // before graph mutation so a future native lowering cannot emit a graph whose chemistry
        // prefix is complete while an interaction block is silently absent.
        let d = boundary.model_dim;
        let pair = boundary.pair_dim;
        let pair_ff = boundary.pair_ff_dim;
        let residue_ff = boundary.residue_ff_dim;
        for layer in 0..boundary.interaction_layers {
            let prefix = format!("interaction.{layer}");
            for (suffix, expected) in [
                ("residue_attention_norm.weight", vec![d]),
                ("residue_attention_norm.bias", vec![d]),
                ("pair_attention_norm.weight", vec![pair]),
                ("pair_attention_norm.bias", vec![pair]),
                ("attention.query.weight", vec![d, d]),
                ("attention.key.weight", vec![d, d]),
                ("attention.value.weight", vec![d, d]),
                ("attention.output.weight", vec![d, d]),
                ("attention.output.bias", vec![d]),
            ] {
                let name = format!("{prefix}.{suffix}");
                let tensor = self.tensor(&name)?;
                if tensor.dims() != expected.as_slice() {
                    return Err(candle_core::Error::Msg(format!(
                        "Foundation encoder tensor `{name}` has shape {:?}, expected {expected:?}",
                        tensor.dims()
                    )));
                }
            }
            for head in 0..boundary.attention_heads {
                let name = format!("{prefix}.attention.pair_bias.{head}.weight");
                let tensor = self.tensor(&name)?;
                let expected = vec![1, pair];
                if tensor.dims() != expected.as_slice() {
                    return Err(candle_core::Error::Msg(format!(
                        "Foundation encoder tensor `{name}` has shape {:?}, expected {expected:?}",
                        tensor.dims()
                    )));
                }
            }
            for (suffix, expected) in [
                ("residue_to_pair_norm.weight", vec![d]),
                ("residue_to_pair_norm.bias", vec![d]),
                ("pair_update_left.weight", vec![pair, d]),
                ("pair_update_left.bias", vec![pair]),
                ("pair_update_right.weight", vec![pair, d]),
                ("pair_update_right.bias", vec![pair]),
                ("pair_update_out.weight", vec![pair, pair]),
                ("pair_update_out.bias", vec![pair]),
                ("pair_transition_norm.weight", vec![pair]),
                ("pair_transition_norm.bias", vec![pair]),
                ("pair_transition_in.weight", vec![pair_ff, pair]),
                ("pair_transition_in.bias", vec![pair_ff]),
                ("pair_transition_out.weight", vec![pair, pair_ff]),
                ("pair_transition_out.bias", vec![pair]),
                ("residue_transition_norm.weight", vec![d]),
                ("residue_transition_norm.bias", vec![d]),
                ("residue_transition_in.weight", vec![residue_ff, d]),
                ("residue_transition_in.bias", vec![residue_ff]),
                ("residue_transition_out.weight", vec![d, residue_ff]),
                ("residue_transition_out.bias", vec![d]),
            ] {
                let name = format!("{prefix}.{suffix}");
                let tensor = self.tensor(&name)?;
                if tensor.dims() != expected.as_slice() {
                    return Err(candle_core::Error::Msg(format!(
                        "Foundation encoder tensor `{name}` has shape {:?}, expected {expected:?}",
                        tensor.dims()
                    )));
                }
            }
        }
        Ok(())
    }
}
