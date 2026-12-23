use redeem_onnx::OnnxGraph;
use crate::{FoundationCheckpointMetadata, FoundationModelConfig, FoundationTargetNormalizationConfig};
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
    pub fn with_zero_heads(config: &crate::FoundationModelConfig) -> Self {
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
    pub fn build_forward_graph(&self) -> redeem_onnx::Result<OnnxGraph> {
        super::forward::build_foundation_forward_graph(self.metadata, self.initializers)
    }

    /// Build only the named atom and context input boundary.
    ///
    /// This hook is plumbing for exporters that assemble the numerical encoder in a later stage.
    /// It intentionally does not add model nodes, outputs, or placeholder initializers.
    pub fn build_atom_input_graph(&self) -> OnnxGraph {
        super::forward::build_foundation_input_graph(self.metadata)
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
    ) -> redeem_onnx::Result<OnnxGraph>;
}

