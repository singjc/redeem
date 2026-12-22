//! Opt-in ONNX export hooks for the version-neutral Foundation forward contract.
//!
//! The graph is assembled explicitly rather than tracing Candle execution. The hook keeps the
//! public model API unchanged while making the deployable tensor contract and checkpoint tensor
//! names inspectable in tests and downstream exporters.

use candle_core::{DType, Device, Tensor};
use candle_onnx_export::{
    ops, Attribute, Dim, Node, OnnxGraph, Shape, TensorData, TensorElementType, Value,
};
use std::collections::HashMap;
use std::path::Path;

use super::config::FoundationMs2OutputActivation;
use super::{FoundationCheckpointMetadata, FoundationExportManifest};

const FOUNDATION_PAIR_FF_DIM: usize = 512;
/// Number of pair interaction blocks the ONNX interaction chain composes.
const FOUNDATION_EXPORT_INTERACTION_LAYERS: usize = 2;

/// Named checkpoint tensors independent of Candle's `VarBuilder` namespace API.
///
/// Checkpoint names are kept opaque so each model revision can provide the names it needs without
/// making the ONNX exporter enumerate or depend on `VarBuilder` internals.
#[derive(Debug, Clone)]
pub struct FoundationTensorTable {
    tensors: HashMap<String, Tensor>,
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

/// Map a native `FoundationModel` VarMap/checkpoint name to the exporter namespace.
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
        Self { tensors }
    }

    /// Fold factorized structured instrument-context tables into the plain embedding tables the
    /// graph builders read (see [`crate::foundation::layers::fold_instrument_context_tensors`]).
    pub fn with_folded_instrument_context(
        &self,
        spec: &crate::foundation::acquisition_context::FoundationInstrumentContextSpec,
    ) -> candle_core::Result<Self> {
        let mut tensors = self.tensors.clone();
        crate::foundation::layers::fold_instrument_context_tensors(&mut tensors, spec, true)?;
        Ok(Self { tensors })
    }

    pub fn tensor(&self, name: &str) -> candle_core::Result<&Tensor> {
        self.tensors.get(name).ok_or_else(|| {
            candle_core::Error::Msg(format!("missing Foundation checkpoint tensor `{name}`"))
        })
    }

    pub fn initializer(
        &self,
        checkpoint_name: &str,
        initializer_name: &str,
    ) -> candle_core::Result<TensorData> {
        let tensor = self.tensor(checkpoint_name)?;
        let dims = tensor
            .dims()
            .iter()
            .map(|&dim| dim as i64)
            .collect::<Vec<_>>();
        let result = match tensor.dtype() {
            DType::F32 => TensorData::from_f32(
                initializer_name,
                &dims,
                &tensor
                    .flatten_all()?
                    .to_vec1()
                    .map_err(|e| candle_core::Error::Msg(e.to_string()))?,
            ),
            DType::F64 => TensorData::from_f64(
                initializer_name,
                &dims,
                &tensor
                    .flatten_all()?
                    .to_vec1()
                    .map_err(|e| candle_core::Error::Msg(e.to_string()))?,
            ),
            DType::U8 => TensorData::from_u8(
                initializer_name,
                &dims,
                &tensor
                    .flatten_all()?
                    .to_vec1()
                    .map_err(|e| candle_core::Error::Msg(e.to_string()))?,
            ),
            DType::U32 => TensorData::from_u32(
                initializer_name,
                &dims,
                &tensor
                    .flatten_all()?
                    .to_vec1()
                    .map_err(|e| candle_core::Error::Msg(e.to_string()))?,
            ),
            DType::I64 => TensorData::from_i64(
                initializer_name,
                &dims,
                &tensor
                    .flatten_all()?
                    .to_vec1()
                    .map_err(|e| candle_core::Error::Msg(e.to_string()))?,
            ),
            dtype => {
                return Err(candle_core::Error::Msg(format!(
                    "unsupported Foundation initializer dtype {dtype:?}"
                )));
            }
        };
        result.map_err(|error| candle_core::Error::Msg(error.to_string()))
    }

    /// Validate the complete namespace and dimensions required by the native pair encoder boundary.
    ///
    /// This intentionally does not infer aliases or synthesize parameters. It is used before any
    /// graph mutation so unsupported or incomplete checkpoints fail closed.
    pub(crate) fn validate_encoder_namespace(
        &self,
        boundary: &super::pair_encoder::PairEncoderExportBoundary,
    ) -> candle_core::Result<()> {
        let prefix = if boundary.checkpoint_prefix.is_empty() {
            "chemistry"
        } else {
            boundary.checkpoint_prefix
        };
        let required = format!("{prefix}.graph");
        if !self.tensors.keys().any(|name| name.starts_with(&required)) {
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

/// Inspectable decomposition of the v3 pair-aware encoder slice.
///
/// This is deliberately metadata only. It does not emit executable ONNX nodes or claim
/// numerical parity. The shape strings use `B` for batch and `L` for the fixed v3 token axis.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PairEncoderGraphDecomposition {
    pub tensors: Vec<(&'static str, &'static str)>,
    pub initializers: Vec<&'static str>,
    pub layers: Vec<&'static str>,
}

/// Return the exact v3 graph-message, pair-state, and pair-conditioned-attention plan.
pub fn v3_pair_encoder_decomposition() -> PairEncoderGraphDecomposition {
    PairEncoderGraphDecomposition {
        tensors: vec![
            ("atom_hidden", "[B*L,20,64]"),
            ("adjacency", "[B*L,20,20]"),
            ("atom_mask", "[B*L,20]"),
            ("residue_hidden", "[B,L,192]"),
            ("pair_state", "[B,L,L,128]"),
            ("qkv", "[B,4,L,48]"),
            ("attention_scores", "[B,4,L,L]"),
        ],
        initializers: vec![
            "chemistry.graph.0.self.weight",
            "chemistry.graph.0.self.bias",
            "chemistry.graph.0.neighbor.weight",
            "chemistry.graph.0.neighbor.bias",
            "chemistry.graph.0.output.weight",
            "chemistry.graph.0.output.bias",
            "chemistry.graph.0.norm.weight",
            "chemistry.graph.0.norm.bias",
            "chemistry.graph.1.self.weight",
            "chemistry.graph.1.self.bias",
            "chemistry.graph.1.neighbor.weight",
            "chemistry.graph.1.neighbor.bias",
            "chemistry.graph.1.output.weight",
            "chemistry.graph.1.output.bias",
            "chemistry.graph.1.norm.weight",
            "chemistry.graph.1.norm.bias",
            "interaction.0.attention.query.weight",
            "interaction.0.attention.key.weight",
            "interaction.0.attention.value.weight",
            "interaction.0.attention.output.weight",
            "interaction.0.attention.output.bias",
            "interaction.0.attention.pair_bias.0.weight",
            "interaction.0.attention.pair_bias.1.weight",
            "interaction.0.attention.pair_bias.2.weight",
            "interaction.0.attention.pair_bias.3.weight",
        ],
        layers: vec![
            "for each of 2 graph layers: degree=reduce_sum(adjacency), neighbor=normalize(adjacency)*atom_hidden, self/neighbor projections, relu, output projection, residual LayerNorm, atom mask",
            "pool masked atom states per residue to residue_hidden [B,L,192]",
            "initialize pair_state [B,L,L,128] from residue features and relative features",
            "pair block 0: LayerNorm residue and pair states",
            "pair-conditioned attention: Q/K/V [B,4,L,48], scaled scores [B,4,L,L], add four learned pair bias projections, key mask, softmax, output projection, query mask",
            "pair update: project residue state to left/right [B,L,128], broadcast to [B,L,L,128], (left + right + left*right), output projection, residual, pair mask",
            "pair transition: LayerNorm, 128->512 relu, 512->128, residual, pair mask",
            "residue transition: LayerNorm, 192->768 relu, 768->192, residual, token mask",
            "repeat pair block 1 with the same shapes and per-block parameter prefix",
        ],
    }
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

/// Export context shared by explicit Foundation model hooks.
///
/// Keeping metadata and checkpoint-backed head values together makes the export boundary explicit
/// without exposing the model's private Candle layers to runtime callers.
#[derive(Debug, Clone)]
pub struct FoundationExportContext<'a> {
    pub metadata: &'a FoundationCheckpointMetadata,
    pub initializers: &'a FoundationExportInitializers,
}

impl<'a> FoundationExportContext<'a> {
    pub fn new(
        metadata: &'a FoundationCheckpointMetadata,
        initializers: &'a FoundationExportInitializers,
    ) -> Self {
        Self {
            metadata,
            initializers,
        }
    }

    /// Build the stable Foundation graph contract from this export context.
    pub fn build_forward_graph(&self) -> candle_onnx_export::Result<OnnxGraph> {
        build_foundation_forward_graph(self.metadata, self.initializers)
    }

    /// Build only the named atom and context input boundary.
    ///
    /// This hook is plumbing for exporters that assemble the numerical encoder in a later stage.
    /// It intentionally does not add model nodes, outputs, or placeholder initializers.
    pub fn build_atom_input_graph(&self) -> OnnxGraph {
        build_foundation_input_graph(self.metadata)
    }
}

/// Model-owned boundary for exporting the complete forward contract.
///
/// The implementation lives with `FoundationModel`, which owns the native backbone and
/// specialist configuration. The current implementation deliberately delegates to the checked
/// composition gate instead of assembling disconnected graph slices or inventing parameters.
pub trait FoundationModelExport {
    fn export_forward(
        &self,
        context: FoundationExportContext<'_>,
    ) -> candle_onnx_export::Result<OnnxGraph>;
}

///
/// This is intentionally narrower than the full Foundation exporter: callers provide the
/// `[batch, model_dim]` representation produced by the encoder, and this hook emits the actual
/// checkpoint-backed `y = x @ weight.T + bias` computation. It is safe to use as a reusable graph
/// slice and does not claim to export the encoder or CCS/MS2 specialists.
pub fn build_foundation_rt_head_graph(
    metadata: &FoundationCheckpointMetadata,
    initializers: &FoundationExportInitializers,
) -> candle_onnx_export::Result<OnnxGraph> {
    let model_dim = metadata.model.peptide.model_dim;
    if initializers.rt_weight.len() != model_dim {
        return Err(candle_onnx_export::Error::InvalidGraph(format!(
            "RT weight has {} values, expected {model_dim}",
            initializers.rt_weight.len()
        )));
    }
    if initializers.rt_bias.len() != 1 {
        return Err(candle_onnx_export::Error::InvalidGraph(format!(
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
) -> candle_onnx_export::Result<OnnxGraph> {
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
            .map_err(|error| candle_onnx_export::Error::InvalidGraph(error.to_string()))?;
        if initializer.dims != expected {
            return Err(candle_onnx_export::Error::InvalidGraph(format!(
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
) -> candle_onnx_export::Result<OnnxGraph> {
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
            .map_err(|e| candle_onnx_export::Error::InvalidGraph(e.to_string()))?;
        if initializer.dims != expected {
            return Err(candle_onnx_export::Error::InvalidGraph(format!(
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
            .map_err(|e| candle_onnx_export::Error::InvalidGraph(e.to_string()))?,
    );
    graph.add_initializer(
        TensorData::from_i64("ms2_task_cleavage_index", &[], &[1])
            .map_err(|e| candle_onnx_export::Error::InvalidGraph(e.to_string()))?,
    );
    graph.add_initializer(
        TensorData::from_i64("ms2_task_shape_dim", &[1], &[d as i64])
            .map_err(|e| candle_onnx_export::Error::InvalidGraph(e.to_string()))?,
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
            .map_err(|e| candle_onnx_export::Error::InvalidGraph(e.to_string()))?,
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
        FoundationMs2OutputActivation::SoftplusV0138 => {
            add_stable_softplus_v0138(&mut graph, "ms2", "intensity_logits", "intensity")?;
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
) -> candle_onnx_export::Result<OnnxGraph> {
    if metadata.model.specialists.mobility_length_mass {
        return Err(candle_onnx_export::Error::InvalidGraph(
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
            .map_err(|e| candle_onnx_export::Error::InvalidGraph(e.to_string()))?;
        if init.dims != expected {
            return Err(candle_onnx_export::Error::InvalidGraph(format!(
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
            .map_err(|e| candle_onnx_export::Error::InvalidGraph(e.to_string()))?,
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

/// Build one native mobility-specialist Transformer block.
pub fn build_foundation_mobility_transformer_graph(
    metadata: &FoundationCheckpointMetadata,
    tensors: &FoundationTensorTable,
    index: usize,
) -> candle_onnx_export::Result<OnnxGraph> {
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
) -> candle_onnx_export::Result<OnnxGraph> {
    let specialist = &metadata.model.specialists;
    if !specialist.enabled || !specialist.ms2 {
        return Err(candle_onnx_export::Error::InvalidGraph(
            "native MS2 specialist is disabled in checkpoint configuration".into(),
        ));
    }
    let limit = if context {
        specialist.ms2_context_layers
    } else {
        specialist.ms2_fragment_layers
    };
    if index >= limit {
        return Err(candle_onnx_export::Error::InvalidGraph(format!(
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
fn build_foundation_transformer_graph_with_namespace(
    metadata: &FoundationCheckpointMetadata,
    tensors: &FoundationTensorTable,
    namespace: &str,
    index: usize,
) -> candle_onnx_export::Result<OnnxGraph> {
    let d = metadata.model.peptide.model_dim;
    let heads = metadata.model.peptide.num_attention_heads;
    let ff = metadata.model.peptide.transformer_ff_dim;
    if d == 0 || heads == 0 || d % heads != 0 {
        return Err(candle_onnx_export::Error::InvalidGraph(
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
            .map_err(|e| candle_onnx_export::Error::InvalidGraph(e.to_string()))?;
        if init.dims != expected.iter().map(|v| *v as i64).collect::<Vec<_>>() {
            return Err(candle_onnx_export::Error::InvalidGraph(format!(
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
                .map_err(|e| candle_onnx_export::Error::InvalidGraph(e.to_string()))?,
        );
    }
    graph.add_initializer(
        TensorData::from_i64("shape.batch_index", &[], &[0])
            .map_err(|e| candle_onnx_export::Error::InvalidGraph(e.to_string()))?,
    );
    graph.add_initializer(
        TensorData::from_i64("shape.sequence_index", &[], &[1])
            .map_err(|e| candle_onnx_export::Error::InvalidGraph(e.to_string()))?,
    );
    graph.add_initializer(
        TensorData::from_i64("shape.axes", &[1], &[0])
            .map_err(|e| candle_onnx_export::Error::InvalidGraph(e.to_string()))?,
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
            .map_err(|e| candle_onnx_export::Error::InvalidGraph(e.to_string()))?,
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
            .map_err(|e| candle_onnx_export::Error::InvalidGraph(e.to_string()))?,
    );
    graph.add_initializer(
        TensorData::from_i64(&format!("{namespace}.head_dim"), &[1], &[h as i64])
            .map_err(|e| candle_onnx_export::Error::InvalidGraph(e.to_string()))?,
    );
    for (name, value) in [
        ("scale", (h as f32).sqrt()),
        ("one", 1.0),
        ("neg_inf", -10_000.0),
    ] {
        graph.add_initializer(
            TensorData::from_f32(name, &[], &[value])
                .map_err(|e| candle_onnx_export::Error::InvalidGraph(e.to_string()))?,
        );
    }
    for (name, value) in [("axis.1", 1i64), ("axis.2", 2i64)] {
        graph.add_initializer(
            TensorData::from_i64(name, &[1], &[value])
                .map_err(|e| candle_onnx_export::Error::InvalidGraph(e.to_string()))?,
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

/// Build the first executable operation in the production pair encoder.
///
/// `pair_encoder::encode_residues` applies `chemistry.atom_input` to flattened atom
/// feature rows. Keeping this slice at that internal `[batch_atoms, features]`
/// boundary preserves the existing four-dimensional public input contract while
/// exposing the real checkpoint-backed GEMM.
pub fn build_foundation_atom_input_gemm_graph(
    metadata: &FoundationCheckpointMetadata,
    tensors: &FoundationTensorTable,
) -> candle_onnx_export::Result<OnnxGraph> {
    let features = metadata.model.peptide.atom_feature_dim;
    let hidden = metadata.model.peptide.graph_hidden_dim;
    let weight = tensors
        .initializer("chemistry.atom_input.weight", "chemistry.atom_input.weight")
        .map_err(|error| candle_onnx_export::Error::InvalidGraph(error.to_string()))?;
    let bias = tensors
        .initializer("chemistry.atom_input.bias", "chemistry.atom_input.bias")
        .map_err(|error| candle_onnx_export::Error::InvalidGraph(error.to_string()))?;
    if weight.dims != vec![hidden as i64, features as i64] {
        return Err(candle_onnx_export::Error::InvalidGraph(format!(
            "atom input weight has shape {:?}, expected [{hidden}, {features}]",
            weight.dims
        )));
    }
    if bias.dims != vec![hidden as i64] {
        return Err(candle_onnx_export::Error::InvalidGraph(format!(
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
) -> candle_onnx_export::Result<OnnxGraph> {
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

fn build_foundation_flat_atom_mask_graph(
    metadata: &FoundationCheckpointMetadata,
) -> candle_onnx_export::Result<OnnxGraph> {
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
) -> candle_onnx_export::Result<OnnxGraph> {
    let hidden = metadata.model.peptide.graph_hidden_dim;
    let weight = tensors
        .initializer(weight_name, "layer.weight")
        .map_err(|error| candle_onnx_export::Error::InvalidGraph(error.to_string()))?;
    let bias = tensors
        .initializer(bias_name, "layer.bias")
        .map_err(|error| candle_onnx_export::Error::InvalidGraph(error.to_string()))?;
    if weight.dims != vec![hidden as i64, hidden as i64] {
        return Err(candle_onnx_export::Error::InvalidGraph(format!(
            "masked residual weight has shape {:?}, expected [{hidden}, {hidden}]",
            weight.dims
        )));
    }
    if bias.dims != vec![hidden as i64] {
        return Err(candle_onnx_export::Error::InvalidGraph(format!(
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
) -> candle_onnx_export::Result<OnnxGraph> {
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
            .map_err(|error| candle_onnx_export::Error::InvalidGraph(error.to_string()))?;
        if initializer.dims != expected {
            return Err(candle_onnx_export::Error::InvalidGraph(format!(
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
            .map_err(|error| candle_onnx_export::Error::InvalidGraph(error.to_string()))?;
        graph.add_initializer(initializer);
    }

    let degrees = ops::reduce_sum_axes(&mut graph, adjacency.clone(), &[2], true, "degrees")?;
    let epsilon = TensorData::from_f32("degree_epsilon", &[], &[1e-6])
        .map_err(|error| candle_onnx_export::Error::InvalidGraph(error.to_string()))?;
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
) -> candle_onnx_export::Result<OnnxGraph> {
    let atoms = metadata.model.peptide.max_atoms_per_residue;
    let graph_hidden = metadata.model.peptide.graph_hidden_dim;
    let features = metadata.model.peptide.atom_feature_dim;
    let model_dim = metadata.model.peptide.model_dim;
    let graph_weight = tensors
        .initializer(
            "chemistry.graph_to_residue.weight",
            "chemistry.graph_to_residue.weight",
        )
        .map_err(|error| candle_onnx_export::Error::InvalidGraph(error.to_string()))?;
    let graph_bias = tensors
        .initializer(
            "chemistry.graph_to_residue.bias",
            "chemistry.graph_to_residue.bias",
        )
        .map_err(|error| candle_onnx_export::Error::InvalidGraph(error.to_string()))?;
    let raw_weight = tensors
        .initializer(
            "chemistry.raw_to_residue.weight",
            "chemistry.raw_to_residue.weight",
        )
        .map_err(|error| candle_onnx_export::Error::InvalidGraph(error.to_string()))?;
    let raw_bias = tensors
        .initializer(
            "chemistry.raw_to_residue.bias",
            "chemistry.raw_to_residue.bias",
        )
        .map_err(|error| candle_onnx_export::Error::InvalidGraph(error.to_string()))?;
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
            return Err(candle_onnx_export::Error::InvalidGraph(format!(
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
        .map_err(|error| candle_onnx_export::Error::InvalidGraph(error.to_string()))?;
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
) -> candle_onnx_export::Result<OnnxGraph> {
    let sequence = metadata.model.peptide.max_sequence_len;
    let model_dim = metadata.model.peptide.model_dim;
    let residue_weight = tensors
        .initializer(
            "sequence.residue_embedding.weight",
            "sequence.residue_embedding.weight",
        )
        .map_err(|error| candle_onnx_export::Error::InvalidGraph(error.to_string()))?;
    let position_weight = tensors
        .initializer(
            "sequence.position_embedding.weight",
            "sequence.position_embedding.weight",
        )
        .map_err(|error| candle_onnx_export::Error::InvalidGraph(error.to_string()))?;
    let norm_weight = tensors
        .initializer("sequence.input_norm.weight", "sequence.input_norm.weight")
        .map_err(|error| candle_onnx_export::Error::InvalidGraph(error.to_string()))?;
    let norm_bias = tensors
        .initializer("sequence.input_norm.bias", "sequence.input_norm.bias")
        .map_err(|error| candle_onnx_export::Error::InvalidGraph(error.to_string()))?;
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
            return Err(candle_onnx_export::Error::InvalidGraph(format!(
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
    .map_err(|error| candle_onnx_export::Error::InvalidGraph(error.to_string()))?;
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
            .map_err(|e| candle_onnx_export::Error::InvalidGraph(e.to_string()))?,
    );
    graph.add_initializer(
        TensorData::from_i64("position_embedding.unsqueeze_axes", &[1], &[0])
            .map_err(|e| candle_onnx_export::Error::InvalidGraph(e.to_string()))?,
    );
    graph.add_initializer(
        TensorData::from_i64("position_embedding.slice_start", &[1], &[0])
            .map_err(|e| candle_onnx_export::Error::InvalidGraph(e.to_string()))?,
    );
    graph.add_initializer(
        TensorData::from_i64("position_embedding.slice_axis", &[1], &[0])
            .map_err(|e| candle_onnx_export::Error::InvalidGraph(e.to_string()))?,
    );
    graph.add_initializer(
        TensorData::from_i64("position_embedding.slice_step", &[1], &[1])
            .map_err(|e| candle_onnx_export::Error::InvalidGraph(e.to_string()))?,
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

/// Build the checkpoint-backed native pair-state initialization boundary.
///
/// The chemistry input is token-aligned `[B,T,A]`: task-token rows must already be zero, exactly
/// as `initialize_pair_state` creates them before broadcasting the two chemistry projections. This
/// keeps the operation slice executable without inventing a second public model input contract.
pub fn build_foundation_pair_initialization_graph(
    metadata: &FoundationCheckpointMetadata,
    tensors: &FoundationTensorTable,
) -> candle_onnx_export::Result<OnnxGraph> {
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
            .map_err(|e| candle_onnx_export::Error::InvalidGraph(e.to_string()))?,
    );
    graph.add_initializer(
        TensorData::from_i64("pair_rows.tail", &[1], &[pair_dim as i64])
            .map_err(|e| candle_onnx_export::Error::InvalidGraph(e.to_string()))?,
    );
    graph.add_initializer(
        TensorData::from_i64("pair_rows.token_index", &[], &[1])
            .map_err(|e| candle_onnx_export::Error::InvalidGraph(e.to_string()))?,
    );
    graph.add_initializer(
        TensorData::from_i64("pair_rows.unsqueeze_axes", &[1], &[0])
            .map_err(|e| candle_onnx_export::Error::InvalidGraph(e.to_string()))?,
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
            .map_err(|error| candle_onnx_export::Error::InvalidGraph(error.to_string()))?;
        if initializer.dims != expected.iter().map(|&dim| dim as i64).collect::<Vec<_>>() {
            return Err(candle_onnx_export::Error::InvalidGraph(format!(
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
            .map_err(|e| candle_onnx_export::Error::InvalidGraph(e.to_string()))?,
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
            .map_err(|e| candle_onnx_export::Error::InvalidGraph(e.to_string()))?,
    );
    graph.add_initializer(
        TensorData::from_i64("pair_shape.unsqueeze_axes", &[1], &[0])
            .map_err(|e| candle_onnx_export::Error::InvalidGraph(e.to_string()))?,
    );
    graph.add_initializer(
        TensorData::from_i64("pair_shape.batch", &[1], &[-1])
            .map_err(|e| candle_onnx_export::Error::InvalidGraph(e.to_string()))?,
    );
    graph.add_initializer(
        TensorData::from_i64("pair_shape.tail", &[1], &[pair_dim as i64])
            .map_err(|e| candle_onnx_export::Error::InvalidGraph(e.to_string()))?,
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
) -> candle_onnx_export::Result<OnnxGraph> {
    build_foundation_pair_interaction_graph_at(metadata, tensors, 0)
}

/// Build the second native residue-pair interaction block from `interaction.1.*` tensors.
pub fn build_foundation_pair_interaction_1_graph(
    metadata: &FoundationCheckpointMetadata,
    tensors: &FoundationTensorTable,
) -> candle_onnx_export::Result<OnnxGraph> {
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
) -> candle_onnx_export::Result<OnnxGraph> {
    let layers = metadata.model.peptide.transformer_layers;
    if layers == 0 {
        return Err(candle_onnx_export::Error::InvalidGraph(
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

/// Compose the native pair interaction chain with final output normalization.
///
/// This is the smallest checkpoint-backed post-encoder slice. It preserves the chain's public
/// task-plus-residue `pair_hidden` boundary, masks, and exact checkpoint initializers while
/// exposing the normalized residue state and pair state together.
pub fn build_foundation_post_encoder_graph(
    metadata: &FoundationCheckpointMetadata,
    tensors: &FoundationTensorTable,
) -> candle_onnx_export::Result<OnnxGraph> {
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
) -> candle_onnx_export::Result<OnnxGraph> {
    let post_encoder = build_foundation_post_encoder_graph(metadata, tensors)?;
    let specialist = build_foundation_ms2_specialist_head_graph(metadata, tensors)?;
    let tokens = metadata.model.peptide.max_sequence_len + 4;
    let d = metadata.model.peptide.model_dim;
    let channels = metadata.model.peptide.ms2_fragment_channels;
    let specialist_config = &metadata.model.specialists;
    if !specialist_config.enabled || !specialist_config.ms2 {
        return Err(candle_onnx_export::Error::InvalidGraph(
            "native MS2 specialist is disabled in checkpoint configuration".into(),
        ));
    }
    if specialist_config.ms2_fragment_tokens {
        return Err(candle_onnx_export::Error::InvalidGraph(
            "native MS2 composed export does not support fragment-token mode".into(),
        ));
    }
    if !specialist_config.ms2_residual_blend {
        return Err(candle_onnx_export::Error::InvalidGraph(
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
            .map_err(|e| candle_onnx_export::Error::InvalidGraph(e.to_string()))?;
        if init.dims != expected.iter().map(|v| *v as i64).collect::<Vec<_>>() {
            return Err(candle_onnx_export::Error::InvalidGraph(format!(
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
                .map_err(|error| candle_onnx_export::Error::InvalidGraph(error.to_string()))?,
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
            .map_err(|e| candle_onnx_export::Error::InvalidGraph(e.to_string()))?,
    );
    graph.add_initializer(
        TensorData::from_i64("base_task_shape_length_index", &[], &[1])
            .map_err(|e| candle_onnx_export::Error::InvalidGraph(e.to_string()))?,
    );
    graph.add_initializer(
        TensorData::from_i64("base_task_shape_minus_five", &[], &[5])
            .map_err(|e| candle_onnx_export::Error::InvalidGraph(e.to_string()))?,
    );
    graph.add_initializer(
        TensorData::from_i64("base_task_shape_unsqueeze_axes", &[1], &[0])
            .map_err(|e| candle_onnx_export::Error::InvalidGraph(e.to_string()))?,
    );
    graph.add_initializer(
        TensorData::from_i64("base_task_shape_tail_dim", &[1], &[d as i64])
            .map_err(|e| candle_onnx_export::Error::InvalidGraph(e.to_string()))?,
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
            .map_err(|e| candle_onnx_export::Error::InvalidGraph(e.to_string()))?,
    );
    graph.add_initializer(
        TensorData::from_i64("ms2_shape.index_length", &[], &[1])
            .map_err(|e| candle_onnx_export::Error::InvalidGraph(e.to_string()))?,
    );
    graph.add_initializer(
        TensorData::from_i64("ms2_shape.axes", &[1], &[0])
            .map_err(|e| candle_onnx_export::Error::InvalidGraph(e.to_string()))?,
    );
    graph.add_initializer(
        TensorData::from_i64(
            "ms2_shape.ff",
            &[1],
            &[metadata.model.peptide.transformer_ff_dim as i64],
        )
        .map_err(|e| candle_onnx_export::Error::InvalidGraph(e.to_string()))?,
    );
    graph.add_initializer(
        TensorData::from_i64("ms2_shape.channels", &[1], &[channels as i64])
            .map_err(|e| candle_onnx_export::Error::InvalidGraph(e.to_string()))?,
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
        FoundationMs2OutputActivation::SoftplusV0138 => {
            add_stable_softplus_v0138(&mut graph, "base", "base_logits", "base_output")?;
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
            .map_err(|e| candle_onnx_export::Error::InvalidGraph(e.to_string()))?,
    );
    graph.add_initializer(
        TensorData::from_f32("blend_gate_minus_one", &[], &[-1.0])
            .map_err(|e| candle_onnx_export::Error::InvalidGraph(e.to_string()))?,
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
) -> candle_onnx_export::Result<OnnxGraph> {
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
) -> candle_onnx_export::Result<OnnxGraph> {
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

fn compose_fragment(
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

/// Splice a checkpoint-backed encoder fragment into an owning graph.
///
/// This is the narrow graph-ownership bridge used by model-owned lowering. Input and output maps
/// are explicit so private encoder implementations cannot rely on accidental node names.
#[cfg(feature = "onnx-export")]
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
) -> candle_onnx_export::Result<()> {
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
) -> candle_onnx_export::Result<()> {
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
) -> candle_onnx_export::Result<()> {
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
) -> candle_onnx_export::Result<()> {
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
) -> candle_onnx_export::Result<()> {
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
) -> candle_onnx_export::Result<()> {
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
) -> candle_onnx_export::Result<OnnxGraph> {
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
) -> candle_onnx_export::Result<()> {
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
) -> candle_onnx_export::Result<()> {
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
) -> candle_onnx_export::Result<()> {
    if graph_layers == 0 {
        return Err(candle_onnx_export::Error::InvalidGraph(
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
) -> candle_onnx_export::Result<()> {
    let atoms = metadata.model.peptide.max_atoms_per_residue as i64;
    let features = metadata.model.peptide.atom_feature_dim as i64;
    for (name, values) in [
        ("atom_features_shape", vec![-1, atoms, features]),
        ("adjacency_shape", vec![-1, atoms, atoms]),
        ("atom_mask_shape", vec![-1, atoms]),
    ] {
        graph.add_initializer(
            TensorData::from_i64(name, &[values.len() as i64], &values)
                .map_err(|e| candle_onnx_export::Error::InvalidGraph(e.to_string()))?,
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
) -> candle_onnx_export::Result<OnnxGraph> {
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
            .map_err(|e| candle_onnx_export::Error::InvalidGraph(e.to_string()))?,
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
        .map_err(|e| candle_onnx_export::Error::InvalidGraph(e.to_string()))?,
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
) -> candle_onnx_export::Result<()> {
    graph.add_initializer(
        TensorData::from_i64("residue_sequence.batch_index", &[], &[0])
            .map_err(|e| candle_onnx_export::Error::InvalidGraph(e.to_string()))?,
    );
    graph.add_initializer(
        TensorData::from_i64("residue_sequence.length_index", &[], &[1])
            .map_err(|e| candle_onnx_export::Error::InvalidGraph(e.to_string()))?,
    );
    graph.add_initializer(
        TensorData::from_i64(
            "residue_sequence.model_dim",
            &[1],
            &[metadata.model.peptide.model_dim as i64],
        )
        .map_err(|e| candle_onnx_export::Error::InvalidGraph(e.to_string()))?,
    );
    graph.add_initializer(
        TensorData::from_i64("residue_sequence.unsqueeze_axes", &[1], &[0])
            .map_err(|e| candle_onnx_export::Error::InvalidGraph(e.to_string()))?,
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
) -> candle_onnx_export::Result<OnnxGraph> {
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
) -> candle_onnx_export::Result<OnnxGraph> {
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
) -> candle_onnx_export::Result<()> {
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
) -> candle_onnx_export::Result<()> {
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
) -> candle_onnx_export::Result<()> {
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

/// Build a native residue-pair interaction block at the requested checkpoint index.
///
/// Every parameter is loaded from the exact `interaction.{index}.*` namespace.
fn build_foundation_pair_interaction_graph_at(
    metadata: &FoundationCheckpointMetadata,
    tensors: &FoundationTensorTable,
    index: usize,
) -> candle_onnx_export::Result<OnnxGraph> {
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
            .map_err(|e| candle_onnx_export::Error::InvalidGraph(e.to_string()))?;
        let expected_i64 = expected.iter().map(|&v| v as i64).collect::<Vec<_>>();
        if init.dims != expected_i64 {
            return Err(candle_onnx_export::Error::InvalidGraph(format!(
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
                .map_err(|e| candle_onnx_export::Error::InvalidGraph(e.to_string()))?,
        );
    }
    for (name, value) in [
        ("shape.runtime.batch_index", 0i64),
        ("shape.runtime.token_index", 1i64),
        ("shape.runtime.unsqueeze_axes", 0i64),
    ] {
        graph.add_initializer(
            TensorData::from_i64(name, &[], &[value])
                .map_err(|e| candle_onnx_export::Error::InvalidGraph(e.to_string()))?,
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
            .map_err(|e| candle_onnx_export::Error::InvalidGraph(e.to_string()))?,
    );
    graph.add_initializer(
        TensorData::from_i64("shape.runtime.pair_dim", &[1], &[pair_dim as i64])
            .map_err(|e| candle_onnx_export::Error::InvalidGraph(e.to_string()))?,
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
                .map_err(|e| candle_onnx_export::Error::InvalidGraph(e.to_string()))?,
        );
    }
    graph.add_initializer(
        TensorData::from_i64("shape.pair.bias.unsqueeze_axes", &[1], &[0])
            .map_err(|e| candle_onnx_export::Error::InvalidGraph(e.to_string()))?,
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
            .map_err(|e| candle_onnx_export::Error::InvalidGraph(e.to_string()))?,
    );
    graph.add_initializer(
        TensorData::from_i64(
            "shape.attention.tail",
            &[2],
            &[heads as i64, head_dim as i64],
        )
        .map_err(|e| candle_onnx_export::Error::InvalidGraph(e.to_string()))?,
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
            .map_err(|e| candle_onnx_export::Error::InvalidGraph(e.to_string()))?,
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
            .map_err(|e| candle_onnx_export::Error::InvalidGraph(e.to_string()))?,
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
                .map_err(|e| candle_onnx_export::Error::InvalidGraph(e.to_string()))?,
        );
    }
    for (name, axes) in [
        ("axes.unsqueeze.1", vec![1]),
        ("axes.unsqueeze.2", vec![2]),
        ("axes.unsqueeze.3", vec![3]),
    ] {
        graph.add_initializer(
            TensorData::from_i64(name, &[1], &axes)
                .map_err(|e| candle_onnx_export::Error::InvalidGraph(e.to_string()))?,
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
                &super::pair_encoder::context_isolation_bias_values(tokens),
            )
            .map_err(|e| candle_onnx_export::Error::InvalidGraph(e.to_string()))?,
        );
        // The token axis is dynamic: crop the max-length bias to the runtime [tokens, tokens].
        // Task tokens come first, so the top-left block is the bias for any shorter batch.
        for (name, values) in [
            ("context_isolation_bias.starts", [0i64, 0]),
            ("context_isolation_bias.axes", [0i64, 1]),
        ] {
            graph.add_initializer(
                TensorData::from_i64(name, &[2], &values)
                    .map_err(|e| candle_onnx_export::Error::InvalidGraph(e.to_string()))?,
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
pub fn build_foundation_output_normalization_graph(
    metadata: &FoundationCheckpointMetadata,
    tensors: &FoundationTensorTable,
) -> candle_onnx_export::Result<OnnxGraph> {
    let model_dim = metadata.model.peptide.model_dim;
    let tokens = metadata.model.peptide.max_sequence_len + 4;
    for (name, expected) in [
        ("output.residue_norm.weight", vec![model_dim]),
        ("output.residue_norm.bias", vec![model_dim]),
    ] {
        let tensor = tensors
            .tensor(name)
            .map_err(|error| candle_onnx_export::Error::InvalidGraph(error.to_string()))?;
        if tensor.dims() != expected.as_slice() {
            return Err(candle_onnx_export::Error::InvalidGraph(format!(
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
                .map_err(|error| candle_onnx_export::Error::InvalidGraph(error.to_string()))?,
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
pub fn build_foundation_transformer_feed_forward_graph(
    metadata: &FoundationCheckpointMetadata,
    tensors: &FoundationTensorTable,
    namespace: &str,
) -> candle_onnx_export::Result<OnnxGraph> {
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
            .map_err(|error| candle_onnx_export::Error::InvalidGraph(error.to_string()))?;
        if initializer.dims != expected.iter().map(|&dim| dim as i64).collect::<Vec<_>>() {
            return Err(candle_onnx_export::Error::InvalidGraph(format!(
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
pub fn export_foundation_forward_graph(
    context: FoundationExportContext<'_>,
) -> candle_onnx_export::Result<OnnxGraph> {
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
) -> candle_onnx_export::Result<OnnxGraph> {
    let specialists = &metadata.model.specialists;
    if specialists.ms2_residual_blend || specialists.ms2_fragment_tokens {
        let mut unsupported = Vec::new();
        if specialists.ms2_residual_blend {
            unsupported.push("MS2 residual/base-blend");
        }
        if specialists.ms2_fragment_tokens {
            unsupported.push("MS2 fragment-token");
        }
        return Err(candle_onnx_export::Error::InvalidGraph(format!(
            "Foundation forward composition is blocked: the checkpoint configuration enables {} path(s), but those exact checkpoint-backed MS2 variants are not lowered; full 13-input RT/CCS/MS2 export remains disabled until they are lowered",
            unsupported.join(" and ")
        )));
    }
    Err(candle_onnx_export::Error::InvalidGraph(
        "Foundation forward composition is blocked: the exact chain from the native 13-input boundary is not yet lowered: atom/context inputs -> chemistry atom projection and graph message passing -> residue pooling and sequence embeddings -> pair initialization and pair-conditioned attention -> RT/CCS/MS2 task representations -> mobility/CCS transformer -> MS2 context and fragment transformers -> RT, CCS, and MS2 heads. Private-layer/API blocker: FoundationModel.peptide owns a private FoundationPeptideModel, PairTaskPeptideModel.encoder owns private Candle GraphMessageLayer and PeptideTransformerBlock values, existing specialist builders accept only produced tensors, and candle_onnx_export has no native Candle-module lowering or graph-splice API. The lowered MS2 residual/base-blend is not the blocker; these checkpoint-backed encoder and specialist slices cannot be replaced with identities, zero weights, or placeholder initializers".to_string(),
    ))
}

/// Internal name of `instrument_present` after [`append_instrument_present_resolution`].
#[cfg(feature = "onnx-export")]
const INSTRUMENT_PRESENT_RESOLVED: &str = "instrument_present_resolved";

/// Native inference resolves a caller's instrument id through the structured context's
/// `inference_ids` alias and then re-encodes it with `set_context`, so a context that aliases to
/// id 0 (an untrained combination) runs as fully unknown, `instrument_present = 0`. The folded
/// tables already read the alias row; this masks the presence flag the same way:
/// `instrument_present_resolved = instrument_present * known[instrument_ids]` with
/// `known[i] = (alias(i) != 0)`.
#[cfg(feature = "onnx-export")]
fn append_instrument_present_resolution(
    graph: &mut OnnxGraph,
    metadata: &FoundationCheckpointMetadata,
) -> candle_onnx_export::Result<()> {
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
            .map_err(|e| candle_onnx_export::Error::InvalidGraph(e.to_string()))?,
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
fn splice_resolved_context(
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
) -> candle_onnx_export::Result<OnnxGraph> {
    let specialists = &metadata.model.specialists;
    if !specialists.enabled || !specialists.rt || !specialists.mobility_ccs || !specialists.ms2 {
        return Err(candle_onnx_export::Error::InvalidGraph(
            "Foundation forward export requires RT, mobility/CCS, and MS2 specialists to be enabled".into(),
        ));
    }
    if specialists.ms2_fragment_tokens {
        return Err(candle_onnx_export::Error::InvalidGraph(
            "Foundation forward export does not support MS2 fragment-token mode".into(),
        ));
    }
    if metadata.model.peptide.acquisition_invariant_ccs {
        // The graph implements neither the MS2-key attention mask nor the NCE/instrument-free
        // RT/CCS specialist context; refuse rather than diverge from native inference.
        return Err(candle_onnx_export::Error::InvalidGraph(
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
            .map_err(|error| candle_onnx_export::Error::InvalidGraph(error.to_string()))?,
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
) -> candle_onnx_export::Result<OnnxGraph> {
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
            .map_err(|e| candle_onnx_export::Error::InvalidGraph(e.to_string()))?,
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
            .map_err(|e| candle_onnx_export::Error::InvalidGraph(e.to_string()))?,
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
        .map_err(|e| candle_onnx_export::Error::InvalidGraph(e.to_string()))?,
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
        .map_err(|e| candle_onnx_export::Error::InvalidGraph(e.to_string()))?,
        "relative_pair_features_full",
    )?;
    graph.add_initializer(
        TensorData::from_i64("relative.sequence_index", &[], &[1])
            .map_err(|e| candle_onnx_export::Error::InvalidGraph(e.to_string()))?,
    );
    graph.add_initializer(
        TensorData::from_i64("relative.task_count", &[], &[4])
            .map_err(|e| candle_onnx_export::Error::InvalidGraph(e.to_string()))?,
    );
    graph.add_initializer(
        TensorData::from_i64("relative.starts", &[2], &[0, 0])
            .map_err(|e| candle_onnx_export::Error::InvalidGraph(e.to_string()))?,
    );
    graph.add_initializer(
        TensorData::from_i64("relative.axes", &[2], &[1, 2])
            .map_err(|e| candle_onnx_export::Error::InvalidGraph(e.to_string()))?,
    );
    graph.add_initializer(
        TensorData::from_i64("relative.steps", &[2], &[1, 1])
            .map_err(|e| candle_onnx_export::Error::InvalidGraph(e.to_string()))?,
    );
    graph.add_initializer(
        TensorData::from_i64("relative.unsqueeze_axes", &[1], &[0])
            .map_err(|e| candle_onnx_export::Error::InvalidGraph(e.to_string()))?,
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
) -> candle_onnx_export::Result<OnnxGraph> {
    let sequence = metadata.model.peptide.max_sequence_len;
    if sequence < 2 {
        return Err(candle_onnx_export::Error::InvalidGraph(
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
                .map_err(|error| candle_onnx_export::Error::InvalidGraph(error.to_string()))?,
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
            .map_err(|error| candle_onnx_export::Error::InvalidGraph(error.to_string()))?,
    );
    graph.add_initializer(
        TensorData::from_i64("cleavage.one", &[1], &[1])
            .map_err(|error| candle_onnx_export::Error::InvalidGraph(error.to_string()))?,
    );
    graph.add_initializer(
        TensorData::from_i64("cleavage.starts_left", &[1], &[0])
            .map_err(|error| candle_onnx_export::Error::InvalidGraph(error.to_string()))?,
    );
    graph.add_initializer(
        TensorData::from_i64("cleavage.starts_right", &[1], &[1])
            .map_err(|error| candle_onnx_export::Error::InvalidGraph(error.to_string()))?,
    );
    graph.add_initializer(
        TensorData::from_i64("cleavage.axes", &[1], &[1])
            .map_err(|error| candle_onnx_export::Error::InvalidGraph(error.to_string()))?,
    );
    graph.add_initializer(
        TensorData::from_i64("cleavage.steps", &[1], &[1])
            .map_err(|error| candle_onnx_export::Error::InvalidGraph(error.to_string()))?,
    );
    graph.add_initializer(
        TensorData::from_i64("cleavage.unsqueeze_axes", &[1], &[0])
            .map_err(|error| candle_onnx_export::Error::InvalidGraph(error.to_string()))?,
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
) -> candle_onnx_export::Result<OnnxGraph> {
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
            .map_err(|error| candle_onnx_export::Error::InvalidGraph(error.to_string()))?;
        let expected = shape.iter().map(|v| *v as usize).collect::<Vec<_>>();
        if tensor.dims() != expected.as_slice() {
            return Err(candle_onnx_export::Error::InvalidGraph(format!(
                "{name} has shape {:?}, expected {shape:?}",
                tensor.dims()
            )));
        }
        graph.add_initializer(
            tensors
                .initializer(name, name)
                .map_err(|error| candle_onnx_export::Error::InvalidGraph(error.to_string()))?,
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

fn add_initializer(graph: &mut OnnxGraph, name: &str, dims: &[usize], values: &[f32]) {
    let dims = dims.iter().map(|dim| *dim as i64).collect::<Vec<_>>();
    if let Ok(tensor) = TensorData::from_f32(name, &dims, values) {
        graph.add_initializer(tensor);
    }
}

/// Emit the numerically stable v0138 Softplus used natively:
/// `relu(x) + log(1 + exp(-beta * |x|)) / beta`, so large logits cannot overflow `exp`.
fn add_stable_softplus_v0138(
    graph: &mut OnnxGraph,
    prefix: &str,
    input: &str,
    output: &str,
) -> candle_onnx_export::Result<()> {
    let beta = format!("{prefix}_softplus_beta");
    let neg_beta = format!("{prefix}_softplus_neg_beta");
    let one = format!("{prefix}_softplus_one");
    for (name, value) in [(&beta, 5.0f32), (&neg_beta, -5.0), (&one, 1.0)] {
        graph.add_initializer(
            TensorData::from_f32(name, &[], &[value])
                .map_err(|e| candle_onnx_export::Error::InvalidGraph(e.to_string()))?,
        );
    }
    let positive = format!("{prefix}_softplus_positive");
    let abs = format!("{prefix}_softplus_abs");
    let scaled = format!("{prefix}_softplus_scaled");
    let exp = format!("{prefix}_softplus_exp");
    let exp_one = format!("{prefix}_softplus_exp_one");
    let log = format!("{prefix}_softplus_log");
    let tail = format!("{prefix}_softplus_tail");
    add_raw_node(graph, "Relu", &positive, vec![input.into()], vec![]);
    add_raw_node(graph, "Abs", &abs, vec![input.into()], vec![]);
    add_raw_node(graph, "Mul", &scaled, vec![abs, neg_beta], vec![]);
    add_raw_node(graph, "Exp", &exp, vec![scaled], vec![]);
    add_raw_node(graph, "Add", &exp_one, vec![exp, one], vec![]);
    add_raw_node(graph, "Log", &log, vec![exp_one], vec![]);
    add_raw_node(graph, "Div", &tail, vec![log, beta], vec![]);
    add_raw_node(graph, "Add", output, vec![positive, tail], vec![]);
    Ok(())
}

/// Rank-preserving `x @ W^T + b` for inputs of any rank >= 2 (Gemm only accepts rank 2).
fn add_batched_linear(
    graph: &mut OnnxGraph,
    input: &str,
    weight: &str,
    bias: &str,
    output: &str,
) -> String {
    let weight_t = format!("{output}_weight_t");
    let matmul = format!("{output}_matmul");
    add_raw_node(
        graph,
        "Transpose",
        &weight_t,
        vec![weight.into()],
        vec![Attribute::ints("perm", vec![1, 0])],
    );
    add_raw_node(
        graph,
        "MatMul",
        &matmul,
        vec![input.into(), weight_t],
        vec![],
    );
    add_raw_node(graph, "Add", output, vec![matmul, bias.into()], vec![]);
    output.to_owned()
}

fn add_raw_node(
    graph: &mut OnnxGraph,
    op_type: &str,
    output_name: &str,
    inputs: Vec<String>,
    attributes: Vec<Attribute>,
) {
    let node_name = graph.unique_name(output_name);
    let node = attributes.into_iter().fold(
        Node::new(node_name, op_type, inputs, vec![output_name.to_string()]),
        |node, attr| node.with_attr(attr),
    );
    graph.add_node(node);
}

fn add_named_slice_i64(
    graph: &mut OnnxGraph,
    input: &Value,
    starts: &[i64],
    ends: &[i64],
    axes: &[i64],
    output: &str,
    shape: Shape,
) -> Value {
    let starts_name = format!("{output}.starts");
    let ends_name = format!("{output}.ends");
    let axes_name = format!("{output}.axes");
    for (name, values) in [
        (starts_name.as_str(), starts),
        (ends_name.as_str(), ends),
        (axes_name.as_str(), axes),
    ] {
        if let Ok(tensor) = TensorData::from_i64(name, &[values.len() as i64], values) {
            graph.add_initializer(tensor);
        }
    }
    add_raw_node(
        graph,
        "Slice",
        output,
        vec![input.name.clone(), starts_name, ends_name, axes_name],
        vec![],
    );
    Value::new(output, TensorElementType::Float32, shape)
}

/// Add a one-axis Slice whose end is read from a runtime input dimension.
fn add_runtime_end_slice(
    graph: &mut OnnxGraph,
    input: &Value,
    start: i64,
    axis: i64,
    end_source: &Value,
    output: &str,
    shape: Shape,
    subtract_one: bool,
) -> Value {
    let prefix = output.replace('.', "_");
    let axis_index = format!("{prefix}.axis_index");
    let start_name = format!("{prefix}.start");
    let axis_name = format!("{prefix}.axis");
    let step_name = format!("{prefix}.step");
    let unsqueeze_axes = format!("{prefix}.unsqueeze_axes");
    let minus_one = format!("{prefix}.minus_one");
    graph.add_initializer(
        TensorData::from_i64(&axis_index, &[], &[axis]).expect("valid runtime slice axis"),
    );
    graph.add_initializer(
        TensorData::from_i64(&start_name, &[1], &[start]).expect("valid runtime slice start"),
    );
    graph.add_initializer(
        TensorData::from_i64(&axis_name, &[1], &[axis]).expect("valid runtime slice axis vector"),
    );
    graph.add_initializer(
        TensorData::from_i64(&step_name, &[1], &[1]).expect("valid runtime slice step"),
    );
    graph.add_initializer(
        TensorData::from_i64(&unsqueeze_axes, &[1], &[0]).expect("valid runtime unsqueeze axis"),
    );
    if subtract_one {
        graph.add_initializer(
            TensorData::from_i64(&minus_one, &[], &[1]).expect("valid runtime slice decrement"),
        );
    }
    add_raw_node(
        graph,
        "Shape",
        &format!("{prefix}.shape"),
        vec![end_source.name.clone()],
        vec![],
    );
    add_raw_node(
        graph,
        "Gather",
        &format!("{prefix}.end_scalar"),
        vec![format!("{prefix}.shape"), axis_index],
        vec![Attribute::int("axis", 0)],
    );
    let end_scalar = if subtract_one {
        let name = format!("{prefix}.end_scalar_minus_one");
        add_raw_node(
            graph,
            "Sub",
            &name,
            vec![format!("{prefix}.end_scalar"), minus_one],
            vec![],
        );
        name
    } else {
        format!("{prefix}.end_scalar")
    };
    add_raw_node(
        graph,
        "Unsqueeze",
        &format!("{prefix}.end"),
        vec![end_scalar, unsqueeze_axes],
        vec![],
    );
    add_raw_node(
        graph,
        "Slice",
        output,
        vec![
            input.name.clone(),
            start_name,
            format!("{prefix}.end"),
            axis_name,
            step_name,
        ],
        vec![],
    );
    Value::new(output, TensorElementType::Float32, shape)
}

fn add_named_squeeze_axes(
    graph: &mut OnnxGraph,
    input: &Value,
    axes: &[i64],
    output: &str,
    shape: Shape,
) -> Value {
    let axes_name = format!("{output}.axes");
    if let Ok(tensor) = TensorData::from_i64(&axes_name, &[axes.len() as i64], axes) {
        graph.add_initializer(tensor);
    }
    add_raw_node(
        graph,
        "Squeeze",
        output,
        vec![input.name.clone(), axes_name],
        vec![],
    );
    Value::new(output, TensorElementType::Float32, shape)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::foundation::{FoundationModelConfig, FoundationTargetNormalizationConfig};
    use std::collections::HashMap;

    fn metadata() -> FoundationCheckpointMetadata {
        FoundationCheckpointMetadata::new(
            FoundationModelConfig::default(),
            FoundationTargetNormalizationConfig::default(),
            vec!["unknown".to_string()],
        )
    }

    fn tensor_table() -> FoundationTensorTable {
        let tensor = Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0], (2, 2), &Device::Cpu).unwrap();
        FoundationTensorTable::from_tensors(HashMap::from([(
            "heads.rt.weight".to_string(),
            tensor,
        )]))
    }

    #[test]
    fn instrument_present_is_masked_where_the_alias_is_unknown() {
        use crate::foundation::acquisition_context::FoundationInstrumentContextSpec;
        let mut metadata = metadata();
        metadata.model.peptide.instrument_vocab_size = 4;
        metadata.model.peptide.instrument_context = Some(FoundationInstrumentContextSpec {
            component_names: vec!["instrument_model".into()],
            component_cardinalities: vec![4],
            components: vec![vec![0], vec![1], vec![2], vec![3]],
            parents: vec![0, 0, 0, 0],
            // Context 1 is untrained and resolves to unknown; context 3 reads context 2.
            inference_ids: vec![0, 0, 2, 2],
        });
        let mut graph = build_foundation_input_graph(&metadata);
        append_instrument_present_resolution(&mut graph, &metadata).unwrap();
        let known = graph
            .initializers()
            .iter()
            .find(|init| init.tensor.name == "instrument_present_resolve.known")
            .expect("known table");
        let values: Vec<f32> = known
            .tensor
            .raw_data
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        assert_eq!(values, [0.0, 0.0, 1.0, 1.0]);
        let mul = graph
            .nodes()
            .iter()
            .find(|node| node.outputs == [INSTRUMENT_PRESENT_RESOLVED])
            .expect("resolved presence node");
        assert_eq!(mul.op_type, "Mul");
        assert_eq!(mul.inputs[0], "instrument_present");

        // Without a structured context only id 0 is unknown.
        let mut plain = super::tests::metadata();
        plain.model.peptide.instrument_vocab_size = 3;
        let mut graph = build_foundation_input_graph(&plain);
        append_instrument_present_resolution(&mut graph, &plain).unwrap();
        let known = graph
            .initializers()
            .iter()
            .find(|init| init.tensor.name == "instrument_present_resolve.known")
            .unwrap();
        assert_eq!(known.tensor.raw_data[..4], 0f32.to_le_bytes());
        assert_eq!(known.tensor.raw_data[4..8], 1f32.to_le_bytes());
    }

    #[test]
    fn tensor_table_supplies_required_initializer_by_opaque_name() {
        let initializer = tensor_table()
            .initializer("heads.rt.weight", "onnx.rt.weight")
            .unwrap();
        assert_eq!(initializer.name, "onnx.rt.weight");
        assert_eq!(initializer.dims, vec![2, 2]);
        assert_eq!(initializer.elem_type, TensorElementType::Float32);
        assert_eq!(initializer.raw_data.len(), 4 * std::mem::size_of::<f32>());
    }

    #[test]
    fn tensor_table_preserves_shape_and_dtype() {
        let tensor = Tensor::from_vec(vec![1u32, 2, 3], (3,), &Device::Cpu).unwrap();
        let table =
            FoundationTensorTable::from_tensors(HashMap::from([("ids".to_string(), tensor)]));
        let initializer = table.initializer("ids", "ids").unwrap();
        assert_eq!(initializer.dims, vec![3]);
        assert_eq!(initializer.elem_type, TensorElementType::Uint32);
        assert_eq!(
            initializer.raw_data,
            [1u32, 2, 3]
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn tensor_table_reports_missing_required_tensor() {
        let error = tensor_table()
            .initializer("heads.ccs.weight", "onnx.ccs.weight")
            .unwrap_err();
        assert!(error
            .to_string()
            .contains("missing Foundation checkpoint tensor `heads.ccs.weight`"));
    }

    #[test]
    fn rt_head_is_a_real_checkpoint_backed_gemm_slice() {
        let metadata = metadata();
        let mut initializers = FoundationExportInitializers::with_zero_heads(&metadata.model);
        initializers.rt_weight[0] = 2.0;
        initializers.rt_bias[0] = -1.0;
        let graph = build_foundation_rt_head_graph(&metadata, &initializers).unwrap();

        assert_eq!(graph.name(), "redeem_foundation_rt_head");
        assert_eq!(graph.inputs()[0].name, "peptide_representation");
        assert_eq!(graph.outputs()[0].name, "rt");
        assert_eq!(graph.outputs()[0].shape.dims.len(), 2);
        assert_eq!(graph.nodes().len(), 1);
        assert_eq!(graph.nodes()[0].op_type, "Gemm");
        assert_eq!(
            graph.nodes()[0].inputs,
            ["peptide_representation", "heads.rt.weight", "heads.rt.bias"]
        );
        assert!(graph.has_initializer("heads.rt.weight"));
        assert!(graph.has_initializer("heads.rt.bias"));
    }

    #[test]
    fn rt_head_rejects_mismatched_checkpoint_shapes() {
        let metadata = metadata();
        let mut initializers = FoundationExportInitializers::with_zero_heads(&metadata.model);
        initializers.rt_weight.pop();
        let error = build_foundation_rt_head_graph(&metadata, &initializers).unwrap_err();
        assert!(error.to_string().contains("RT weight"));
    }

    #[test]
    fn rt_specialist_extracts_rt_and_global_tokens_and_emits_scalar() {
        let metadata = metadata();
        let d = metadata.model.peptide.model_dim;
        let h = metadata.model.specialists.mlp_hidden_dim;
        let b = metadata.model.specialists.mlp_bottleneck_dim;
        let tensors = HashMap::from([
            (
                "specialists.rt.hidden.weight".to_string(),
                Tensor::zeros((h, 2 * d + 6), DType::F32, &Device::Cpu).unwrap(),
            ),
            (
                "specialists.rt.hidden.bias".to_string(),
                Tensor::zeros(h, DType::F32, &Device::Cpu).unwrap(),
            ),
            (
                "specialists.rt.bottleneck.weight".to_string(),
                Tensor::zeros((b, h), DType::F32, &Device::Cpu).unwrap(),
            ),
            (
                "specialists.rt.bottleneck.bias".to_string(),
                Tensor::zeros(b, DType::F32, &Device::Cpu).unwrap(),
            ),
            (
                "specialists.rt.output.weight".to_string(),
                Tensor::zeros((1, b), DType::F32, &Device::Cpu).unwrap(),
            ),
            (
                "specialists.rt.output.bias".to_string(),
                Tensor::zeros(1, DType::F32, &Device::Cpu).unwrap(),
            ),
        ]);
        let graph = build_foundation_rt_specialist_graph(
            &metadata,
            &FoundationTensorTable::from_tensors(tensors),
        )
        .unwrap();
        assert_eq!(graph.inputs()[0].shape.dims.len(), 3);
        assert_eq!(
            graph.inputs()[1].shape.dims,
            vec![Dim::from("batch"), Dim::from(6usize)]
        );
        assert_eq!(graph.outputs()[0].name, "rt");
        assert_eq!(
            graph.outputs()[0].shape.dims,
            vec![Dim::from("batch"), Dim::from(1usize)]
        );
        assert_eq!(
            graph
                .nodes()
                .iter()
                .filter(|node| node.op_type == "Slice")
                .count(),
            2
        );
        assert!(graph.has_initializer("specialists.rt.hidden.weight"));
        assert!(graph.has_initializer("specialists.rt.bottleneck.weight"));
        assert!(graph.has_initializer("specialists.rt.output.weight"));
    }

    #[test]
    fn rt_specialist_rejects_checkpoint_shape_mismatch() {
        let metadata = metadata();
        let d = metadata.model.peptide.model_dim;
        let h = metadata.model.specialists.mlp_hidden_dim;
        let b = metadata.model.specialists.mlp_bottleneck_dim;
        let mut tensors = HashMap::new();
        tensors.insert(
            "specialists.rt.hidden.weight".to_string(),
            Tensor::zeros((h, 2 * d + 5), DType::F32, &Device::Cpu).unwrap(),
        );
        tensors.insert(
            "specialists.rt.hidden.bias".to_string(),
            Tensor::zeros(h, DType::F32, &Device::Cpu).unwrap(),
        );
        tensors.insert(
            "specialists.rt.bottleneck.weight".to_string(),
            Tensor::zeros((b, h), DType::F32, &Device::Cpu).unwrap(),
        );
        tensors.insert(
            "specialists.rt.bottleneck.bias".to_string(),
            Tensor::zeros(b, DType::F32, &Device::Cpu).unwrap(),
        );
        tensors.insert(
            "specialists.rt.output.weight".to_string(),
            Tensor::zeros((1, b), DType::F32, &Device::Cpu).unwrap(),
        );
        tensors.insert(
            "specialists.rt.output.bias".to_string(),
            Tensor::zeros(1, DType::F32, &Device::Cpu).unwrap(),
        );
        let error = build_foundation_rt_specialist_graph(
            &metadata,
            &FoundationTensorTable::from_tensors(tensors),
        )
        .unwrap_err();
        assert!(error.to_string().contains("specialists.rt.hidden.weight"));
    }

    #[test]
    fn atom_input_is_a_checkpoint_backed_gemm_slice() {
        let metadata = metadata();
        let features = metadata.model.peptide.atom_feature_dim;
        let hidden = metadata.model.peptide.graph_hidden_dim;
        let tensors = FoundationTensorTable::from_tensors(HashMap::from([
            (
                "chemistry.atom_input.weight".to_string(),
                Tensor::zeros((hidden, features), DType::F32, &Device::Cpu).unwrap(),
            ),
            (
                "chemistry.atom_input.bias".to_string(),
                Tensor::zeros(hidden, DType::F32, &Device::Cpu).unwrap(),
            ),
        ]));
        let graph = build_foundation_atom_input_gemm_graph(&metadata, &tensors).unwrap();

        assert_eq!(graph.name(), "redeem_foundation_atom_input_gemm");
        assert_eq!(graph.inputs()[0].name, "atom_features_flat");
        assert_eq!(graph.outputs()[0].name, "atom_hidden");
        assert_eq!(graph.nodes().len(), 1);
        assert_eq!(graph.nodes()[0].op_type, "Gemm");
        assert_eq!(
            graph.nodes()[0].inputs,
            [
                "atom_features_flat",
                "chemistry.atom_input.weight",
                "chemistry.atom_input.bias"
            ]
        );
    }

    #[test]
    fn atom_mask_is_applied_to_four_dimensional_atom_hidden_state() {
        let metadata = metadata();
        let graph = build_foundation_atom_mask_graph(&metadata).unwrap();

        assert_eq!(graph.name(), "redeem_foundation_atom_mask");
        assert_eq!(graph.inputs().len(), 2);
        assert_eq!(graph.inputs()[0].name, "atom_hidden");
        assert_eq!(graph.inputs()[0].shape.dims.len(), 4);
        assert_eq!(graph.inputs()[1].name, "atom_mask");
        assert_eq!(graph.inputs()[1].shape.dims.len(), 3);
        assert_eq!(graph.outputs()[0].name, "masked_atom_hidden");
        assert_eq!(graph.outputs()[0].shape.dims.len(), 4);
        assert_eq!(
            graph
                .nodes()
                .iter()
                .map(|node| node.op_type.as_str())
                .collect::<Vec<_>>(),
            ["Unsqueeze", "Mul"]
        );
        assert_eq!(
            graph.nodes()[1].inputs,
            ["atom_hidden", "atom_mask_expanded"]
        );
    }

    #[test]
    fn masked_residual_is_checkpoint_backed_and_masked() {
        let metadata = metadata();
        let hidden = metadata.model.peptide.graph_hidden_dim;
        let mut tensors = HashMap::new();
        tensors.insert(
            "chemistry.graph.0.output.weight".to_string(),
            Tensor::zeros((hidden, hidden), DType::F32, &Device::Cpu).unwrap(),
        );
        tensors.insert(
            "chemistry.graph.0.output.bias".to_string(),
            Tensor::zeros(hidden, DType::F32, &Device::Cpu).unwrap(),
        );
        let graph = build_foundation_masked_linear_residual_graph(
            &metadata,
            &FoundationTensorTable::from_tensors(tensors),
            "chemistry.graph.0.output.weight",
            "chemistry.graph.0.output.bias",
        )
        .unwrap();

        assert_eq!(graph.inputs().len(), 2);
        assert_eq!(graph.outputs()[0].name, "masked_residual");
        assert_eq!(
            graph
                .nodes()
                .iter()
                .map(|node| node.op_type.as_str())
                .collect::<Vec<_>>(),
            ["Gemm", "Add", "Mul"]
        );
        assert!(graph.has_initializer("layer.weight"));
        assert!(graph.has_initializer("layer.bias"));
    }

    #[test]
    fn masked_residual_rejects_checkpoint_shape_mismatch() {
        let metadata = metadata();
        let hidden = metadata.model.peptide.graph_hidden_dim;
        let tensors = FoundationTensorTable::from_tensors(HashMap::from([
            (
                "weight".to_string(),
                Tensor::zeros((hidden, hidden - 1), DType::F32, &Device::Cpu).unwrap(),
            ),
            (
                "bias".to_string(),
                Tensor::zeros(hidden, DType::F32, &Device::Cpu).unwrap(),
            ),
        ]));
        let error =
            build_foundation_masked_linear_residual_graph(&metadata, &tensors, "weight", "bias")
                .unwrap_err();
        assert!(error.to_string().contains("expected"));
    }

    #[test]
    fn graph_to_residue_pooling_is_checkpoint_backed() {
        let metadata = metadata();
        let graph_hidden = metadata.model.peptide.graph_hidden_dim;
        let features = metadata.model.peptide.atom_feature_dim;
        let model_dim = metadata.model.peptide.model_dim;
        let tensors = FoundationTensorTable::from_tensors(HashMap::from([
            (
                "chemistry.graph_to_residue.weight".to_string(),
                Tensor::zeros((model_dim, graph_hidden), DType::F32, &Device::Cpu).unwrap(),
            ),
            (
                "chemistry.graph_to_residue.bias".to_string(),
                Tensor::zeros(model_dim, DType::F32, &Device::Cpu).unwrap(),
            ),
            (
                "chemistry.raw_to_residue.weight".to_string(),
                Tensor::zeros((model_dim, features), DType::F32, &Device::Cpu).unwrap(),
            ),
            (
                "chemistry.raw_to_residue.bias".to_string(),
                Tensor::zeros(model_dim, DType::F32, &Device::Cpu).unwrap(),
            ),
        ]));
        let graph = build_foundation_graph_to_residue_pooling_graph(&metadata, &tensors).unwrap();

        assert_eq!(graph.inputs().len(), 3);
        assert_eq!(graph.inputs()[0].name, "atom_hidden");
        assert_eq!(graph.inputs()[1].name, "atom_mask");
        assert_eq!(graph.inputs()[2].name, "raw_chemistry");
        assert_eq!(graph.outputs()[0].name, "residue_hidden");
        assert!(graph.has_initializer("chemistry.graph_to_residue.weight"));
        assert!(graph.has_initializer("chemistry.raw_to_residue.weight"));
        assert!(graph.nodes().iter().any(|node| node.op_type == "ReduceSum"));
        assert!(graph.nodes().iter().any(|node| node.op_type == "Max"));
    }

    #[test]
    fn residue_embedding_uses_checkpoint_gathers_norm_and_native_mask() {
        let metadata = metadata();
        let sequence = metadata.model.peptide.max_sequence_len;
        let model_dim = metadata.model.peptide.model_dim;
        let tensors = FoundationTensorTable::from_tensors(HashMap::from([
            (
                "sequence.residue_embedding.weight".to_string(),
                Tensor::zeros((21, model_dim), DType::F32, &Device::Cpu).unwrap(),
            ),
            (
                "sequence.position_embedding.weight".to_string(),
                Tensor::zeros((sequence, model_dim), DType::F32, &Device::Cpu).unwrap(),
            ),
            (
                "sequence.input_norm.weight".to_string(),
                Tensor::ones(model_dim, DType::F32, &Device::Cpu).unwrap(),
            ),
            (
                "sequence.input_norm.bias".to_string(),
                Tensor::zeros(model_dim, DType::F32, &Device::Cpu).unwrap(),
            ),
        ]));

        let graph = build_foundation_residue_embedding_graph(&metadata, &tensors).unwrap();

        assert_eq!(graph.inputs().len(), 3);
        assert_eq!(graph.inputs()[1].elem_type, TensorElementType::Uint32);
        assert_eq!(graph.outputs()[0].name, "residue_embeddings");
        assert!(graph.has_initializer("sequence.residue_embedding.weight"));
        assert!(graph.has_initializer("sequence.position_embedding.weight"));
        assert!(graph.nodes().iter().any(|node| node.op_type == "Cast"));
        assert!(graph.nodes().iter().any(|node| node.op_type == "Gather"));
        assert!(graph
            .nodes()
            .iter()
            .any(|node| node.op_type == "LayerNormalization"));
        assert!(graph.nodes().iter().any(|node| node.op_type == "Mul"));
    }

    #[test]
    fn forward_boundary_contract_is_exact_and_uncomposed_until_supported() {
        let mut metadata = metadata();
        metadata.model.specialists.ms2_residual_blend = false;
        metadata.model.specialists.ms2_fragment_tokens = false;
        let manifest = FoundationExportManifest::for_model(&metadata.model);
        let graph = build_foundation_input_graph(&metadata);
        assert_eq!(graph.inputs().len(), 13);
        assert_eq!(
            graph
                .inputs()
                .iter()
                .map(|value| value.name.as_str())
                .collect::<Vec<_>>(),
            manifest.input_names
        );
        assert!(graph.outputs().is_empty());
        assert!(graph.initializers().is_empty());

        let error = build_foundation_forward_graph(
            &metadata,
            &FoundationExportInitializers::with_zero_heads(&metadata.model),
        )
        .unwrap_err();
        assert!(error
            .to_string()
            .contains("Foundation forward composition is blocked"));
        assert!(error.to_string().contains("GraphMessageLayer"));
        assert!(error.to_string().contains("graph-splice API"));
    }

    #[test]
    fn forward_export_keeps_full_chain_blocked_after_ms2_blend_lowering() {
        let mut metadata = metadata();
        metadata.model.specialists.ms2_residual_blend = true;
        metadata.model.specialists.ms2_fragment_tokens = false;

        let error = build_foundation_forward_graph(
            &metadata,
            &FoundationExportInitializers::with_zero_heads(&metadata.model),
        )
        .unwrap_err()
        .to_string();

        assert!(error.contains("Foundation forward composition is blocked"));
        assert!(error.contains("MS2 residual/base-blend"));
        assert!(error.contains("exact checkpoint-backed MS2 variants are not lowered"));
    }

    #[test]
    fn forward_export_reports_fragment_token_blocker_when_enabled() {
        let mut metadata = metadata();
        metadata.model.specialists.ms2_residual_blend = false;
        metadata.model.specialists.ms2_fragment_tokens = true;

        let error = build_foundation_forward_graph(
            &metadata,
            &FoundationExportInitializers::with_zero_heads(&metadata.model),
        )
        .unwrap_err()
        .to_string();

        assert!(error.contains("MS2 fragment-token"));
        assert!(error.contains("exact checkpoint-backed MS2 variants are not lowered"));
    }

    #[test]
    fn ms2_specialist_head_has_post_context_contract_and_native_ops() {
        let metadata = metadata();
        let d = metadata.model.peptide.model_dim;
        let channels = metadata.model.peptide.ms2_fragment_channels;
        let ff_dim = metadata.model.peptide.transformer_ff_dim;
        let mut tensors = HashMap::from([
            (
                "specialists.ms2.fragment_projection.weight".to_string(),
                Tensor::zeros((d, 3 * d), DType::F32, &Device::Cpu).unwrap(),
            ),
            (
                "specialists.ms2.fragment_projection.bias".to_string(),
                Tensor::zeros(d, DType::F32, &Device::Cpu).unwrap(),
            ),
            (
                "specialists.ms2.presence.weight".to_string(),
                Tensor::zeros((channels, d), DType::F32, &Device::Cpu).unwrap(),
            ),
            (
                "specialists.ms2.presence.bias".to_string(),
                Tensor::zeros(channels, DType::F32, &Device::Cpu).unwrap(),
            ),
            (
                "specialists.ms2.intensity.weight".to_string(),
                Tensor::zeros((channels, d), DType::F32, &Device::Cpu).unwrap(),
            ),
            (
                "specialists.ms2.intensity.bias".to_string(),
                Tensor::zeros(channels, DType::F32, &Device::Cpu).unwrap(),
            ),
        ]);
        for index in 0..metadata.model.specialists.ms2_fragment_layers {
            for (suffix, shape) in [
                ("attention_norm.weight", vec![d]),
                ("attention_norm.bias", vec![d]),
                ("attention.query.weight", vec![d, d]),
                ("attention.key.weight", vec![d, d]),
                ("attention.value.weight", vec![d, d]),
                ("attention.output.weight", vec![d, d]),
                ("attention.output.bias", vec![d]),
                ("ff_norm.weight", vec![d]),
                ("ff_norm.bias", vec![d]),
                ("ff_in.weight", vec![ff_dim, d]),
                ("ff_in.bias", vec![ff_dim]),
                ("ff_out.weight", vec![d, ff_dim]),
                ("ff_out.bias", vec![d]),
            ] {
                tensors.insert(
                    format!("specialists.ms2.fragment_transformer.{index}.{suffix}"),
                    Tensor::zeros(shape.as_slice(), DType::F32, &Device::Cpu).unwrap(),
                );
            }
        }
        let table = FoundationTensorTable::from_tensors(tensors);
        let graph = build_foundation_ms2_specialist_head_graph(&metadata, &table).unwrap();
        assert_eq!(graph.inputs().len(), 3);
        assert_eq!(graph.inputs()[0].name, "contextual_residue_embeddings");
        assert_eq!(graph.inputs()[1].name, "ms2_embedding");
        assert_eq!(graph.inputs()[2].name, "cleavage_mask");
        let fragment_hidden_name = if metadata.model.specialists.ms2_fragment_layers == 0 {
            "fragment_hidden".to_string()
        } else {
            format!(
                "fragment_transformer_{}",
                metadata.model.specialists.ms2_fragment_layers - 1
            )
        };
        assert_eq!(graph.outputs()[0].name, "factorized_ms2");
        assert_eq!(graph.outputs()[1].name, fragment_hidden_name);
        assert_eq!(graph.outputs()[2].name, "ms2");
        assert!(graph
            .nodes()
            .iter()
            .any(|node| { node.op_type == "Mul" && node.outputs == ["ms2"] }));
        assert!(graph
            .nodes()
            .iter()
            .any(|node| { node.op_type == "Sigmoid" && node.outputs == ["presence"] }));
        assert!(graph.nodes().iter().any(|node| node.op_type == "Sigmoid"));
        assert!(graph.nodes().iter().any(|node| node.op_type == "Relu"));
        assert!(graph.nodes().iter().any(|node| node.op_type == "Mul"));
    }

    #[test]
    fn ms2_specialist_head_rejects_wrong_checkpoint_shape() {
        let metadata = metadata();
        let d = metadata.model.peptide.model_dim;
        let channels = metadata.model.peptide.ms2_fragment_channels;
        let mut tensors = HashMap::new();
        tensors.insert(
            "specialists.ms2.fragment_projection.weight".to_string(),
            Tensor::zeros((d, 3 * d - 1), DType::F32, &Device::Cpu).unwrap(),
        );
        for (name, shape) in [
            ("fragment_projection.bias", vec![d]),
            ("presence.weight", vec![channels, d]),
            ("presence.bias", vec![channels]),
            ("intensity.weight", vec![channels, d]),
            ("intensity.bias", vec![channels]),
        ] {
            tensors.insert(
                format!("specialists.ms2.{name}"),
                Tensor::zeros(shape, DType::F32, &Device::Cpu).unwrap(),
            );
        }
        let error = build_foundation_ms2_specialist_head_graph(
            &metadata,
            &FoundationTensorTable::from_tensors(tensors),
        )
        .unwrap_err();
        assert!(error.to_string().contains("fragment_projection.weight"));
    }

    #[test]
    fn contextual_task_tokens_preserve_contract_and_checkpoint_context() {
        let metadata = metadata();
        let model_dim = metadata.model.peptide.model_dim;
        let vocab = metadata.model.peptide.instrument_vocab_size;
        let tensors = FoundationTensorTable::from_tensors(HashMap::from([
            (
                "task.embedding".to_string(),
                Tensor::zeros((4, model_dim), DType::F32, &Device::Cpu).unwrap(),
            ),
            (
                "task.ccs_context".to_string(),
                Tensor::zeros((model_dim, 6), DType::F32, &Device::Cpu).unwrap(),
            ),
            (
                "task.ccs_context.bias".to_string(),
                Tensor::zeros(model_dim, DType::F32, &Device::Cpu).unwrap(),
            ),
            (
                "task.ms2_instrument_embedding".to_string(),
                Tensor::zeros((vocab, 32), DType::F32, &Device::Cpu).unwrap(),
            ),
            (
                "task.ms2_context".to_string(),
                Tensor::zeros((model_dim, 37), DType::F32, &Device::Cpu).unwrap(),
            ),
            (
                "task.ms2_context.bias".to_string(),
                Tensor::zeros(model_dim, DType::F32, &Device::Cpu).unwrap(),
            ),
        ]));
        let graph = build_foundation_contextual_task_tokens_graph(&metadata, &tensors).unwrap();
        assert_eq!(graph.inputs().len(), 13);
        assert_eq!(graph.outputs()[0].shape.dims.len(), 3);
        assert_eq!(graph.outputs()[0].name, "contextual_task_tokens");
        for name in [
            "task.embedding",
            "task.ccs_context",
            "task.ms2_instrument_embedding",
            "task.ms2_context",
        ] {
            assert!(graph.has_initializer(name));
        }
        assert_eq!(
            graph
                .initializers()
                .iter()
                .find(|initializer| initializer.tensor.name == "task.ms2_instrument_embedding")
                .unwrap()
                .tensor
                .dims,
            vec![vocab as i64, 32]
        );
        assert_eq!(
            graph
                .initializers()
                .iter()
                .find(|initializer| initializer.tensor.name == "task.ms2_context")
                .unwrap()
                .tensor
                .dims,
            vec![model_dim as i64, 37]
        );
        for (name, expected) in [
            ("scale.charge", 6.0f32),
            ("scale.mz", 1000.0f32),
            ("scale.mass", 3000.0f32),
            ("scale.nce", 100.0f32),
        ] {
            let initializer = graph
                .initializers()
                .iter()
                .find(|initializer| initializer.tensor.name == name)
                .unwrap();
            assert_eq!(initializer.tensor.dims, Vec::<i64>::new());
            assert_eq!(
                f32::from_le_bytes(initializer.tensor.raw_data[..4].try_into().unwrap()),
                expected
            );
        }
        assert!(graph.nodes().iter().any(|node| node.op_type == "Gemm"));
        assert!(graph.nodes().iter().any(|node| node.op_type == "Div"));
    }

    #[test]
    fn explicit_export_context_delegates_to_forward_hook() {
        let metadata = metadata();
        let initializers = FoundationExportInitializers::with_zero_heads(&metadata.model);
        let context = FoundationExportContext::new(&metadata, &initializers);
        let error = export_foundation_forward_graph(context).unwrap_err();
        assert!(error
            .to_string()
            .contains("Foundation forward composition is blocked"));
    }

    #[test]
    fn explicit_export_context_delegates_to_atom_input_hook() {
        let metadata = metadata();
        let initializers = FoundationExportInitializers::default();
        let context = FoundationExportContext::new(&metadata, &initializers);
        let graph = export_foundation_atom_input_graph(context);

        assert_eq!(graph.name(), "redeem_foundation_forward");
        assert_eq!(graph.inputs().len(), 13);
        assert!(graph.outputs().is_empty());
        assert!(graph.nodes().is_empty());
    }

    #[test]
    fn v3_pair_decomposition_records_shapes_names_and_sequence() {
        let plan = v3_pair_encoder_decomposition();
        assert_eq!(plan.tensors[0], ("atom_hidden", "[B*L,20,64]"));
        assert_eq!(plan.tensors[4], ("pair_state", "[B,L,L,128]"));
        assert_eq!(plan.tensors[5], ("qkv", "[B,4,L,48]"));
        assert_eq!(plan.initializers.len(), 25);
        assert!(plan.initializers.contains(&"chemistry.graph.1.norm.bias"));
        assert!(plan
            .initializers
            .contains(&"interaction.0.attention.pair_bias.3.weight"));
        assert_eq!(plan.layers.len(), 9);
        assert!(plan.layers[4].contains("softmax"));
        assert!(plan.layers[5].contains("left*right"));
    }

    fn graph_layer_tensors(hidden: usize) -> FoundationTensorTable {
        let mut tensors = HashMap::new();
        for name in ["self", "neighbor", "output"] {
            tensors.insert(
                format!("chemistry.graph.0.{name}.weight"),
                Tensor::ones((hidden, hidden), DType::F32, &Device::Cpu).unwrap(),
            );
            tensors.insert(
                format!("chemistry.graph.0.{name}.bias"),
                Tensor::ones(hidden, DType::F32, &Device::Cpu).unwrap(),
            );
        }
        tensors.insert(
            "chemistry.graph.0.norm.weight".to_string(),
            Tensor::ones(hidden, DType::F32, &Device::Cpu).unwrap(),
        );
        tensors.insert(
            "chemistry.graph.0.norm.bias".to_string(),
            Tensor::zeros(hidden, DType::F32, &Device::Cpu).unwrap(),
        );
        FoundationTensorTable::from_tensors(tensors)
    }

    #[test]
    fn graph_message_emits_real_aggregation_projection_norm_and_mask() {
        let metadata = metadata();
        let hidden = metadata.model.peptide.graph_hidden_dim;
        let graph =
            build_foundation_graph_message_graph(&metadata, &graph_layer_tensors(hidden), 0)
                .unwrap();

        assert_eq!(graph.inputs().len(), 3);
        assert_eq!(graph.inputs()[0].shape.dims.len(), 3);
        assert_eq!(graph.inputs()[1].shape.dims.len(), 3);
        assert_eq!(graph.inputs()[2].shape.dims.len(), 2);
        assert_eq!(graph.outputs()[0].name, "masked_atom_hidden");
        assert_eq!(graph.outputs()[0].shape.dims.len(), 3);
        assert_eq!(
            graph
                .nodes()
                .iter()
                .map(|node| node.op_type.as_str())
                .collect::<Vec<_>>(),
            [
                "ReduceSum",
                "Max",
                "Div",
                "MatMul",
                "Reshape",
                "Gemm",
                "Reshape",
                "Reshape",
                "Gemm",
                "Reshape",
                "Add",
                "Relu",
                "Reshape",
                "Gemm",
                "Reshape",
                "Add",
                "LayerNormalization",
                "Unsqueeze",
                "Mul"
            ]
        );
        assert!(graph.has_initializer("graph.0.self.weight"));
        assert!(graph.has_initializer("graph.0.norm.bias"));
    }

    #[test]
    fn graph_message_rejects_mismatched_checkpoint_shape() {
        let metadata = metadata();
        let hidden = metadata.model.peptide.graph_hidden_dim;
        let mut tensors = graph_layer_tensors(hidden);
        tensors.tensors.insert(
            "chemistry.graph.0.neighbor.weight".to_string(),
            Tensor::zeros((hidden, hidden - 1), DType::F32, &Device::Cpu).unwrap(),
        );
        let error = build_foundation_graph_message_graph(&metadata, &tensors, 0).unwrap_err();
        assert!(error.to_string().contains("neighbor.weight"));
        assert!(error.to_string().contains("expected"));
    }

    #[test]
    fn pair_interaction_graph_contract_uses_zero_checkpoint_tensors() {
        let metadata = metadata();
        let model_dim = metadata.model.peptide.model_dim;
        let pair_ff_dim = FOUNDATION_PAIR_FF_DIM;
        let residue_ff_dim = metadata.model.peptide.transformer_ff_dim;
        let mut tensors = HashMap::new();
        let specs = [
            ("residue_attention_norm.weight", vec![model_dim]),
            ("residue_attention_norm.bias", vec![model_dim]),
            ("pair_attention_norm.weight", vec![128]),
            ("pair_attention_norm.bias", vec![128]),
            ("attention.query.weight", vec![model_dim, model_dim]),
            ("attention.key.weight", vec![model_dim, model_dim]),
            ("attention.value.weight", vec![model_dim, model_dim]),
            ("attention.output.weight", vec![model_dim, model_dim]),
            ("attention.output.bias", vec![model_dim]),
            ("attention.pair_bias.0.weight", vec![1, 128]),
            ("attention.pair_bias.1.weight", vec![1, 128]),
            ("attention.pair_bias.2.weight", vec![1, 128]),
            ("attention.pair_bias.3.weight", vec![1, 128]),
            ("residue_to_pair_norm.weight", vec![model_dim]),
            ("residue_to_pair_norm.bias", vec![model_dim]),
            ("pair_update_left.weight", vec![128, model_dim]),
            ("pair_update_left.bias", vec![128]),
            ("pair_update_right.weight", vec![128, model_dim]),
            ("pair_update_right.bias", vec![128]),
            ("pair_update_out.weight", vec![128, 128]),
            ("pair_update_out.bias", vec![128]),
            ("pair_transition_norm.weight", vec![128]),
            ("pair_transition_norm.bias", vec![128]),
            ("pair_transition_in.weight", vec![pair_ff_dim, 128]),
            ("pair_transition_in.bias", vec![pair_ff_dim]),
            ("pair_transition_out.weight", vec![128, pair_ff_dim]),
            ("pair_transition_out.bias", vec![128]),
            ("residue_transition_norm.weight", vec![model_dim]),
            ("residue_transition_norm.bias", vec![model_dim]),
            (
                "residue_transition_in.weight",
                vec![residue_ff_dim, model_dim],
            ),
            ("residue_transition_in.bias", vec![residue_ff_dim]),
            (
                "residue_transition_out.weight",
                vec![model_dim, residue_ff_dim],
            ),
            ("residue_transition_out.bias", vec![model_dim]),
        ];
        for (suffix, shape) in specs {
            tensors.insert(
                format!("interaction.0.{suffix}"),
                Tensor::zeros(shape.as_slice(), DType::F32, &Device::Cpu).unwrap(),
            );
            tensors.insert(
                format!("interaction.1.{suffix}"),
                Tensor::ones(shape.as_slice(), DType::F32, &Device::Cpu).unwrap(),
            );
        }
        for head in 4..metadata.model.peptide.num_attention_heads {
            for index in 0..2 {
                tensors.insert(
                    format!("interaction.{index}.attention.pair_bias.{head}.weight"),
                    Tensor::zeros((1, 128), DType::F32, &Device::Cpu).unwrap(),
                );
            }
        }
        let table = FoundationTensorTable::from_tensors(tensors);
        let graph = build_foundation_pair_interaction_graph(&metadata, &table).unwrap();
        let graph_1 = build_foundation_pair_interaction_1_graph(&metadata, &table).unwrap();
        assert_eq!(graph.outputs().len(), 2);
        assert!(!graph.nodes().iter().any(|node| node.op_type == "Dropout"));
        assert!(graph.nodes().iter().any(|node| node.op_type == "Gemm"));
        for node in graph.nodes().iter().filter(|node| node.op_type == "Gemm") {
            let index = graph
                .nodes()
                .iter()
                .position(|candidate| candidate.outputs == node.inputs[0..1])
                .unwrap_or(0);
            assert!(index > 0 || node.inputs[0].contains("flat"));
        }
        assert!(graph.nodes().iter().any(|node| {
            node.outputs
                .iter()
                .any(|name| name == "residue_transition_masked")
        }));
        assert!(graph_1
            .initializers()
            .iter()
            .any(|initializer| initializer.tensor.name == "interaction.1.attention.query.weight"));
        assert!(!graph_1
            .initializers()
            .iter()
            .any(|initializer| initializer.tensor.name.contains("interaction.0.")));
        assert!(graph_1.nodes().iter().any(|node| {
            node.outputs
                .iter()
                .any(|name| name == "pair_transition_masked")
        }));
    }

    #[test]
    fn pair_interaction_chain_contract_composes_masks_and_checkpoint_names() {
        let mut metadata = metadata();
        metadata.model.peptide.transformer_layers = FOUNDATION_EXPORT_INTERACTION_LAYERS;
        let model_dim = metadata.model.peptide.model_dim;
        let pair_ff_dim = FOUNDATION_PAIR_FF_DIM;
        let residue_ff_dim = metadata.model.peptide.transformer_ff_dim;
        let atom_features = metadata.model.peptide.atom_feature_dim;
        let mut tensors = HashMap::new();
        for (name, shape) in [
            ("pair.init_left.weight", vec![128, model_dim]),
            ("pair.init_left.bias", vec![128]),
            ("pair.init_right.weight", vec![128, model_dim]),
            ("pair.init_right.bias", vec![128]),
            ("pair.chemistry_left.weight", vec![128, atom_features]),
            ("pair.chemistry_left.bias", vec![128]),
            ("pair.chemistry_right.weight", vec![128, atom_features]),
            ("pair.chemistry_right.bias", vec![128]),
            ("pair.relative_projection.weight", vec![128, 6]),
            ("pair.relative_projection.bias", vec![128]),
            ("pair.input_norm.weight", vec![128]),
            ("pair.input_norm.bias", vec![128]),
        ] {
            tensors.insert(
                name.to_string(),
                Tensor::zeros(shape.as_slice(), DType::F32, &Device::Cpu).unwrap(),
            );
        }
        for index in 0..2 {
            for (suffix, shape) in [
                ("residue_attention_norm.weight", vec![model_dim]),
                ("residue_attention_norm.bias", vec![model_dim]),
                ("pair_attention_norm.weight", vec![128]),
                ("pair_attention_norm.bias", vec![128]),
                ("attention.query.weight", vec![model_dim, model_dim]),
                ("attention.key.weight", vec![model_dim, model_dim]),
                ("attention.value.weight", vec![model_dim, model_dim]),
                ("attention.output.weight", vec![model_dim, model_dim]),
                ("attention.output.bias", vec![model_dim]),
                ("attention.pair_bias.0.weight", vec![1, 128]),
                ("attention.pair_bias.1.weight", vec![1, 128]),
                ("attention.pair_bias.2.weight", vec![1, 128]),
                ("attention.pair_bias.3.weight", vec![1, 128]),
                ("residue_to_pair_norm.weight", vec![model_dim]),
                ("residue_to_pair_norm.bias", vec![model_dim]),
                ("pair_update_left.weight", vec![128, model_dim]),
                ("pair_update_left.bias", vec![128]),
                ("pair_update_right.weight", vec![128, model_dim]),
                ("pair_update_right.bias", vec![128]),
                ("pair_update_out.weight", vec![128, 128]),
                ("pair_update_out.bias", vec![128]),
                ("pair_transition_norm.weight", vec![128]),
                ("pair_transition_norm.bias", vec![128]),
                ("pair_transition_in.weight", vec![pair_ff_dim, 128]),
                ("pair_transition_in.bias", vec![pair_ff_dim]),
                ("pair_transition_out.weight", vec![128, pair_ff_dim]),
                ("pair_transition_out.bias", vec![128]),
                ("residue_transition_norm.weight", vec![model_dim]),
                ("residue_transition_norm.bias", vec![model_dim]),
                (
                    "residue_transition_in.weight",
                    vec![residue_ff_dim, model_dim],
                ),
                ("residue_transition_in.bias", vec![residue_ff_dim]),
                (
                    "residue_transition_out.weight",
                    vec![model_dim, residue_ff_dim],
                ),
                ("residue_transition_out.bias", vec![model_dim]),
            ] {
                tensors.insert(
                    format!("interaction.{index}.{suffix}"),
                    Tensor::zeros(shape.as_slice(), DType::F32, &Device::Cpu).unwrap(),
                );
            }
            for head in 4..metadata.model.peptide.num_attention_heads {
                tensors.insert(
                    format!("interaction.{index}.attention.pair_bias.{head}.weight"),
                    Tensor::zeros((1, 128), DType::F32, &Device::Cpu).unwrap(),
                );
            }
        }
        tensors.insert(
            "output.residue_norm.weight".to_string(),
            Tensor::ones(model_dim, DType::F32, &Device::Cpu).unwrap(),
        );
        tensors.insert(
            "output.residue_norm.bias".to_string(),
            Tensor::zeros(model_dim, DType::F32, &Device::Cpu).unwrap(),
        );
        let rt_hidden = metadata.model.specialists.mlp_hidden_dim;
        let rt_bottleneck = metadata.model.specialists.mlp_bottleneck_dim;
        for (name, shape) in [
            (
                "specialists.rt.hidden.weight",
                vec![rt_hidden, 2 * model_dim + 6],
            ),
            ("specialists.rt.hidden.bias", vec![rt_hidden]),
            (
                "specialists.rt.bottleneck.weight",
                vec![rt_bottleneck, rt_hidden],
            ),
            ("specialists.rt.bottleneck.bias", vec![rt_bottleneck]),
            ("specialists.rt.output.weight", vec![1, rt_bottleneck]),
            ("specialists.rt.output.bias", vec![1]),
        ] {
            tensors.insert(
                name.to_string(),
                Tensor::zeros(shape.as_slice(), DType::F32, &Device::Cpu).unwrap(),
            );
        }
        let table = FoundationTensorTable::from_tensors(tensors);
        let graph = build_foundation_pair_interaction_chain_graph(&metadata, &table).unwrap();
        assert_eq!(
            graph
                .inputs()
                .iter()
                .map(|value| value.name.as_str())
                .collect::<Vec<_>>(),
            [
                "contextual_task_tokens",
                "residue_embeddings",
                "relative_pair_chemistry",
                "relative_pair_features",
                "token_mask",
                "pair_mask",
            ]
        );
        assert_eq!(
            graph
                .outputs()
                .iter()
                .map(|value| value.name.as_str())
                .collect::<Vec<_>>(),
            ["residue_hidden", "pair_state"]
        );
        assert!(graph
            .nodes()
            .iter()
            .any(|node| node.op_type == "Concat" && node.outputs == ["pair_hidden"]));
        assert!(graph.nodes().iter().any(|node| node
            .inputs
            .contains(&"interaction.0.attention.query.weight".to_string())));
        assert!(graph.nodes().iter().any(|node| node
            .inputs
            .contains(&"interaction.1.attention.query.weight".to_string())));
        assert!(graph.nodes().iter().any(|node| {
            node.op_type == "Unsqueeze" && node.inputs.contains(&"token_mask".to_string())
        }));
        let post_encoder = build_foundation_post_encoder_graph(&metadata, &table).unwrap();
        assert_eq!(
            post_encoder
                .outputs()
                .iter()
                .map(|value| value.name.as_str())
                .collect::<Vec<_>>(),
            ["normalized_hidden", "pair_state"]
        );
        assert_eq!(post_encoder.outputs()[0].shape.dims.len(), 3);
        assert_eq!(post_encoder.outputs()[1].shape.dims.len(), 4);
        assert!(post_encoder.has_initializer("output.residue_norm.weight"));

        let composed = build_foundation_rt_composed_graph(&metadata, &table).unwrap();
        assert_eq!(
            composed
                .inputs()
                .iter()
                .map(|value| value.name.as_str())
                .collect::<Vec<_>>(),
            [
                "contextual_task_tokens",
                "residue_embeddings",
                "relative_pair_chemistry",
                "relative_pair_features",
                "token_mask",
                "pair_mask",
                "rt_context",
            ]
        );
        assert_eq!(
            composed
                .outputs()
                .iter()
                .map(|value| value.name.as_str())
                .collect::<Vec<_>>(),
            ["rt", "normalized_hidden", "pair_state"]
        );
        assert_eq!(
            composed.outputs()[0].shape.dims,
            vec![Dim::from("batch"), Dim::from(1usize)]
        );
        assert!(composed
            .nodes()
            .iter()
            .any(|node| { node.inputs.contains(&"normalized_hidden".to_string()) }));
        assert!(composed.nodes().iter().any(|node| {
            node.op_type == "Gemm"
                && node
                    .inputs
                    .iter()
                    .any(|input| input.contains("specialists.rt.hidden.weight"))
        }));
        assert!(composed.has_initializer("specialists.rt.output.bias"));
    }

    #[test]
    fn mobility_transformer_graph_contract_uses_exact_namespace_and_shapes() {
        let metadata = metadata();
        let d = metadata.model.peptide.model_dim;
        let ff = metadata.model.peptide.transformer_ff_dim;
        let prefix = "specialists.mobility_ccs.transformer.0";
        let mut tensors = HashMap::new();
        for (suffix, shape) in [
            ("attention_norm.weight", vec![d]),
            ("attention_norm.bias", vec![d]),
            ("attention.query.weight", vec![d, d]),
            ("attention.key.weight", vec![d, d]),
            ("attention.value.weight", vec![d, d]),
            ("attention.output.weight", vec![d, d]),
            ("attention.output.bias", vec![d]),
            ("ff_norm.weight", vec![d]),
            ("ff_norm.bias", vec![d]),
            ("ff_in.weight", vec![ff, d]),
            ("ff_in.bias", vec![ff]),
            ("ff_out.weight", vec![d, ff]),
            ("ff_out.bias", vec![d]),
        ] {
            tensors.insert(
                format!("{prefix}.{suffix}"),
                Tensor::zeros(shape.as_slice(), DType::F32, &Device::Cpu).unwrap(),
            );
        }
        let graph = build_foundation_mobility_transformer_graph(
            &metadata,
            &FoundationTensorTable::from_tensors(tensors),
            0,
        )
        .unwrap();
        assert_eq!(graph.inputs().len(), 2);
        assert_eq!(graph.outputs()[0].name, "masked");
        assert_eq!(graph.outputs()[0].shape.dims.len(), 3);
        assert!(graph.nodes().iter().any(|node| node.op_type == "Softmax"));
        assert!(graph
            .nodes()
            .iter()
            .any(|node| node.op_type == "LayerNormalization"));
        assert!(graph.has_initializer(&format!("{prefix}.attention.query.weight")));
        assert!(graph.has_initializer(&format!("{prefix}.ff_out.bias")));
    }

    #[test]
    fn mobility_transformer_graph_rejects_wrong_checkpoint_shape() {
        let metadata = metadata();
        let d = metadata.model.peptide.model_dim;
        let mut tensors = HashMap::new();
        tensors.insert(
            "specialists.mobility_ccs.transformer.0.attention_norm.weight".to_string(),
            Tensor::zeros(d - 1, DType::F32, &Device::Cpu).unwrap(),
        );
        let error = build_foundation_mobility_transformer_graph(
            &metadata,
            &FoundationTensorTable::from_tensors(tensors),
            0,
        )
        .unwrap_err();
        assert!(error.to_string().contains("attention_norm.weight"));
        assert!(error.to_string().contains("expected"));
    }

    #[test]
    fn output_normalization_graph_contract_uses_native_checkpoint_names_and_mask() {
        let metadata = metadata();
        let dim = metadata.model.peptide.model_dim;
        let tensors = FoundationTensorTable::from_tensors(HashMap::from([
            (
                "output.residue_norm.weight".to_string(),
                Tensor::ones(dim, DType::F32, &Device::Cpu).unwrap(),
            ),
            (
                "output.residue_norm.bias".to_string(),
                Tensor::zeros(dim, DType::F32, &Device::Cpu).unwrap(),
            ),
        ]));
        let graph = build_foundation_output_normalization_graph(&metadata, &tensors).unwrap();
        assert_eq!(
            graph
                .nodes()
                .iter()
                .map(|node| node.op_type.as_str())
                .collect::<Vec<_>>(),
            ["LayerNormalization", "Unsqueeze", "Mul"]
        );
        assert_eq!(
            graph.nodes()[0].inputs,
            [
                "hidden",
                "output.residue_norm.weight",
                "output.residue_norm.bias"
            ]
        );
        assert_eq!(
            graph.nodes()[2].inputs,
            ["normalized_hidden", "token_mask_expanded"]
        );
        assert!(graph.has_initializer("output.residue_norm.weight"));
        assert!(graph.has_initializer("output.residue_norm.bias"));
        assert_eq!(graph.outputs()[0].name, "output_hidden");
    }

    #[test]
    fn output_normalization_graph_rejects_missing_checkpoint_weights() {
        let error = build_foundation_output_normalization_graph(
            &metadata(),
            &FoundationTensorTable::from_tensors(HashMap::new()),
        )
        .unwrap_err();
        assert!(error.to_string().contains("output.residue_norm.weight"));
    }

    #[test]
    fn specialist_transformer_feed_forward_is_checkpoint_backed_and_masked() {
        let metadata = metadata();
        let d = metadata.model.peptide.model_dim;
        let ff = metadata.model.peptide.transformer_ff_dim;
        let namespace = "specialists.ms2.context_transformer.0";
        let tensors = FoundationTensorTable::from_tensors(HashMap::from([
            (
                format!("{namespace}.ff_norm.weight"),
                Tensor::ones(d, DType::F32, &Device::Cpu).unwrap(),
            ),
            (
                format!("{namespace}.ff_norm.bias"),
                Tensor::zeros(d, DType::F32, &Device::Cpu).unwrap(),
            ),
            (
                format!("{namespace}.ff_in.weight"),
                Tensor::zeros((ff, d), DType::F32, &Device::Cpu).unwrap(),
            ),
            (
                format!("{namespace}.ff_in.bias"),
                Tensor::zeros(ff, DType::F32, &Device::Cpu).unwrap(),
            ),
            (
                format!("{namespace}.ff_out.weight"),
                Tensor::zeros((d, ff), DType::F32, &Device::Cpu).unwrap(),
            ),
            (
                format!("{namespace}.ff_out.bias"),
                Tensor::zeros(d, DType::F32, &Device::Cpu).unwrap(),
            ),
        ]));
        let graph = build_foundation_transformer_feed_forward_graph(&metadata, &tensors, namespace)
            .unwrap();
        assert_eq!(graph.inputs().len(), 2);
        assert_eq!(graph.outputs()[0].name, "masked_hidden");
        assert!(graph.has_initializer(&format!("{namespace}.ff_in.weight")));
        assert!(graph
            .nodes()
            .iter()
            .any(|node| node.op_type == "LayerNormalization"));
        assert!(graph.nodes().iter().any(|node| node.op_type == "Relu"));
        assert!(graph.nodes().iter().any(|node| node.op_type == "Mul"));
        // Rank-3 input: projections must be batched MatMul, never rank-2-only Gemm.
        assert!(!graph.nodes().iter().any(|node| node.op_type == "Gemm"));
        assert!(graph.nodes().iter().any(|node| node.op_type == "MatMul"));
    }

    #[test]
    fn ms2_specialist_append_rejects_missing_checkpoint_before_splice() {
        let metadata = metadata();
        let mut graph = OnnxGraph::new("ms2_contract");
        let error = append_ms2_specialist_output(
            &mut graph,
            &metadata,
            &FoundationTensorTable::from_tensors(HashMap::new()),
            HashMap::new(),
            "ms2",
        )
        .unwrap_err();
        assert!(graph.nodes().is_empty());
    }

    #[test]
    fn pair_initialization_composes_task_and_residue_hidden_contract() {
        let metadata = metadata();
        let d = metadata.model.peptide.model_dim;
        let sequence = metadata.model.peptide.max_sequence_len;
        let atom_features = metadata.model.peptide.atom_feature_dim;
        let mut tensors = HashMap::new();
        for (name, shape) in [
            ("pair.init_left.weight", vec![128, d]),
            ("pair.init_left.bias", vec![128]),
            ("pair.init_right.weight", vec![128, d]),
            ("pair.init_right.bias", vec![128]),
            ("pair.chemistry_left.weight", vec![128, atom_features]),
            ("pair.chemistry_left.bias", vec![128]),
            ("pair.chemistry_right.weight", vec![128, atom_features]),
            ("pair.chemistry_right.bias", vec![128]),
            ("pair.relative_projection.weight", vec![128, 6]),
            ("pair.relative_projection.bias", vec![128]),
            ("pair.input_norm.weight", vec![128]),
            ("pair.input_norm.bias", vec![128]),
        ] {
            tensors.insert(
                name.to_string(),
                Tensor::zeros(shape, DType::F32, &Device::Cpu).unwrap(),
            );
        }
        let graph = build_foundation_pair_initialization_graph(
            &metadata,
            &FoundationTensorTable::from_tensors(tensors),
        )
        .unwrap();
        assert_eq!(graph.inputs()[0].name, "contextual_task_tokens");
        assert_eq!(
            graph.inputs()[0].shape.dims,
            vec![Dim::from("batch"), Dim::from(4usize), Dim::from(d)]
        );
        assert_eq!(graph.inputs()[1].name, "residue_embeddings");
        assert_eq!(
            graph.inputs()[1].shape.dims,
            vec![Dim::from("batch"), Dim::from("sequence"), Dim::from(d)]
        );
        assert!(graph
            .nodes()
            .iter()
            .any(|node| node.op_type == "Concat" && node.outputs == ["pair_hidden"]));
        assert_eq!(
            graph.outputs()[0].shape.dims,
            vec![
                Dim::from("batch"),
                Dim::from("tokens"),
                Dim::from("tokens"),
                Dim::from(128usize)
            ]
        );
    }
    #[test]
    fn derived_pair_inputs_contract_has_public_inputs_and_fixed_relative_constant() {
        let metadata = metadata();
        let sequence = metadata.model.peptide.max_sequence_len;
        let tokens = sequence + 4;
        let graph = build_foundation_derived_pair_inputs_graph(&metadata).unwrap();
        assert_eq!(graph.inputs().len(), 13);
        assert_eq!(
            graph
                .outputs()
                .iter()
                .map(|value| value.name.as_str())
                .collect::<Vec<_>>(),
            [
                "token_aligned_chemistry",
                "token_mask",
                "pair_mask",
                "relative_pair_features"
            ]
        );
        assert_eq!(graph.outputs()[0].shape.dims.len(), 3);
        assert_eq!(graph.outputs()[1].shape.dims.len(), 2);
        assert_eq!(graph.outputs()[2].shape.dims.len(), 3);
        assert_eq!(graph.outputs()[3].shape.dims.len(), 4);
        assert!(graph.nodes().iter().any(|node| node.op_type == "Max"));
        assert!(graph
            .nodes()
            .iter()
            .any(|node| node.op_type == "Concat" && node.outputs == ["token_mask"]));
        let constant = graph
            .nodes()
            .iter()
            .find(|node| {
                node.op_type == "Constant" && node.outputs == ["relative_pair_features_full"]
            })
            .expect("relative features are a graph Constant sliced to runtime tokens");
        let Attribute::Tensor { tensor, .. } = &constant.attributes[0] else {
            panic!("relative Constant has tensor value")
        };
        assert_eq!(tensor.dims, vec![1, tokens as i64, tokens as i64, 6]);
        let first = tensor.raw_data[..24]
            .chunks_exact(4)
            .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
            .collect::<Vec<_>>();
        assert_eq!(first, vec![0.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
        let offset = ((4 * tokens + 5) * 6) * 4;
        let signed = f32::from_le_bytes(tensor.raw_data[offset..offset + 4].try_into().unwrap());
        assert_eq!(signed, 1.0 / sequence as f32);
        assert!(graph.nodes().iter().any(|node| node.op_type == "ReduceSum"));
        assert!(!graph
            .nodes()
            .iter()
            .any(|node| node.outputs == ["masked_atom_features"]));
    }

    #[test]
    fn specialist_context_bridge_derives_native_scalars_and_cleavage_mask() {
        let metadata = metadata();
        let sequence = metadata.model.peptide.max_sequence_len;
        let graph = build_foundation_specialist_context_graph(&metadata).unwrap();

        assert_eq!(graph.inputs().len(), 13);
        assert_eq!(
            graph
                .outputs()
                .iter()
                .map(|value| value.name.as_str())
                .collect::<Vec<_>>(),
            [
                "rt_context",
                "ccs_context",
                "ms2_scalar_context",
                "cleavage_mask"
            ]
        );
        assert_eq!(
            graph.outputs()[0].shape.dims,
            vec![Dim::from("batch"), Dim::from(6usize)]
        );
        assert_eq!(
            graph.outputs()[3].shape.dims,
            vec![Dim::from("batch"), Dim::from("cleavage")]
        );
        assert_eq!(
            graph
                .nodes()
                .iter()
                .filter(|node| node.op_type == "Div")
                .count(),
            3
        );
        assert_eq!(
            graph
                .nodes()
                .iter()
                .filter(|node| node.op_type == "Slice")
                .count(),
            2
        );
        assert!(graph
            .nodes()
            .iter()
            .any(|node| node.op_type == "Mul" && node.outputs == ["cleavage_mask"]));
        assert_eq!(
            graph
                .nodes()
                .iter()
                .filter(|node| node.op_type == "Identity")
                .count(),
            3
        );
        assert!(graph.has_initializer("context_scale_charge"));
        assert!(graph.has_initializer("context_scale_mz"));
        assert!(graph.has_initializer("context_scale_nce"));
        for (name, expected) in [
            ("context_scale_charge", 6.0f32),
            ("context_scale_mz", 2000.0f32),
            ("context_scale_nce", 50.0f32),
        ] {
            let initializer = graph
                .initializers()
                .iter()
                .find(|initializer| initializer.tensor.name == name)
                .unwrap();
            assert_eq!(initializer.tensor.dims, Vec::<i64>::new());
            assert_eq!(
                f32::from_le_bytes(initializer.tensor.raw_data[..4].try_into().unwrap()),
                expected
            );
        }
    }

    #[test]
    fn native_checkpoint_names_are_normalized_and_export_names_kept() {
        let t = || Tensor::zeros(1, DType::F32, &Device::Cpu).unwrap();
        let table = FoundationTensorTable::from_native_or_export_tensors(HashMap::from([
            (
                "peptide.encoder.chemistry.atom_input.weight".to_string(),
                t(),
            ),
            ("peptide.task.rt.weight".to_string(), t()),
            ("heads.rt.output.weight".to_string(), t()),
        ]));
        assert!(table.tensor("chemistry.atom_input.weight").is_ok());
        assert!(table.tensor("task.rt").is_ok());
        assert!(table.tensor("heads.rt.output.weight").is_ok());
        assert!(table
            .tensor("peptide.encoder.chemistry.atom_input.weight")
            .is_err());
    }

    #[test]
    fn interaction_chain_accepts_configured_depth() {
        let mut metadata = metadata();
        metadata.model.peptide.transformer_layers = 4;
        let error = build_foundation_pair_interaction_chain_graph(
            &metadata,
            &FoundationTensorTable::from_tensors(HashMap::new()),
        )
        .unwrap_err();
        assert!(error
            .to_string()
            .contains("missing Foundation checkpoint tensor"));
    }

    #[test]
    fn ccs_specialist_rejects_length_mass_prior() {
        let mut metadata = metadata();
        metadata.model.specialists.mobility_length_mass = true;
        let error = build_foundation_ccs_specialist_graph(
            &metadata,
            &FoundationTensorTable::from_tensors(HashMap::new()),
        )
        .unwrap_err();
        assert!(error.to_string().contains("mobility_length_mass"));
    }

    #[test]
    fn stable_softplus_lowering_avoids_unbounded_exp() {
        let mut graph = OnnxGraph::new("softplus");
        add_stable_softplus_v0138(&mut graph, "t", "x", "y").unwrap();
        let ops: Vec<_> = graph.nodes().iter().map(|n| n.op_type.as_str()).collect();
        assert_eq!(
            ops,
            ["Relu", "Abs", "Mul", "Exp", "Add", "Log", "Div", "Add"]
        );
        assert!(graph.has_initializer("t_softplus_neg_beta"));
    }
}
