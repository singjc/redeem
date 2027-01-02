//! Production residue-pair/task-token peptide representation.
//!
//! This is the version-free production form of the representation mechanism that
//! proved useful during the foundation-model research: local chemistry is encoded
//! per residue, four learned task tokens join the residue sequence, and an explicit
//! O(L^2) pair state both biases attention and is updated from residue interactions.
//! Historical checkpoint implementations remain private in the historical-checkpoint
//! modules; this module owns only the current production implementation.

use super::chemistry::ATOM_FEATURE_DIM;
use super::config::{CcsContextMode, Config};
use super::featurize::FoundationBatch;
use super::layers::{GraphMessageLayer, InstrumentContextEmbedding, PeptideTransformerBlock};
use super::model::{
    apply_ms2_output_activation, standardized_ccs_physics_baseline, MultiTaskOutput, Output,
    PrecursorContextBatch,
};
use super::runtime::SpecialistConfig;
use candle_core::{DType, Module, ModuleT, Result, Tensor, D};
use candle_nn::{self as nn, ops, Dropout, Embedding, Linear, VarBuilder};
use redeem_nn::layers::LayerNorm;

const TASK_COUNT: usize = 4;
const TASK_RT: usize = 0;
const TASK_CCS: usize = 1;
const TASK_MS2: usize = 2;
const TASK_GLOBAL: usize = 3;
// Pair widths come from `Config::pair_dim()` / `pair_ff_dim()` (default 128 / 512).
const RELATIVE_FEATURE_DIM: usize = 6;
const CCS_TASK_CONTEXT_DIM: usize = 6;
const MS2_TASK_INSTRUMENT_DIM: usize = 32;
const MS2_TASK_CONTEXT_SCALAR_DIM: usize = 5;

/// Native ownership boundary for exporting the production pair encoder.
///
/// The encoder remains responsible for declaring its exact tensor contract and native
/// checkpoint namespaces. The ONNX exporter may use this contract to lower standard nodes, but
/// it must not reconstruct private Candle layers from guessed dimensions or aliases.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PairEncoderExportBoundary {
    pub model_dim: usize,
    pub attention_heads: usize,
    pub graph_hidden_dim: usize,
    pub pair_dim: usize,
    pub pair_ff_dim: usize,
    pub residue_ff_dim: usize,
    pub sequence_len: usize,
    pub graph_layers: usize,
    pub interaction_layers: usize,
    pub checkpoint_prefix: &'static str,
}

#[derive(Debug, Clone)]
struct PairRepresentation {
    foundation: Output,
    rt_embedding: Tensor,
    ccs_embedding: Tensor,
    ms2_embedding: Tensor,
    pair_embeddings: Tensor,
}

/// Auxiliary predictions are training-only; public RT/CCS/MS2 outputs remain unchanged.
#[derive(Debug, Clone)]
pub(crate) struct PairTaskAuxiliaryPredictions {
    pub(crate) pair_logits: Tensor,
    pub(crate) chemistry_summary: Tensor,
    pub(crate) conformation_proxy: Option<Tensor>,
}

#[derive(Clone)]
struct PairConditionedSelfAttention {
    query: Linear,
    key: Linear,
    value: Linear,
    output: Linear,
    pair_bias_heads: Vec<Linear>,
    num_heads: usize,
    head_dim: usize,
    pair_dim: usize,
}

impl PairConditionedSelfAttention {
    fn new(
        model_dim: usize,
        num_heads: usize,
        pair_dim: usize,
        vb: VarBuilder<'_>,
    ) -> Result<Self> {
        let head_dim = model_dim / num_heads;
        let pair_bias_heads = (0..num_heads)
            .map(|head| nn::linear_no_bias(pair_dim, 1, vb.pp(format!("pair_bias.{head}"))))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            query: nn::linear_no_bias(model_dim, model_dim, vb.pp("query"))?,
            key: nn::linear_no_bias(model_dim, model_dim, vb.pp("key"))?,
            value: nn::linear_no_bias(model_dim, model_dim, vb.pp("value"))?,
            output: nn::linear(model_dim, model_dim, vb.pp("output"))?,
            pair_bias_heads,
            num_heads,
            head_dim,
            pair_dim,
        })
    }

    fn forward(
        &self,
        hidden: &Tensor,
        pair: &Tensor,
        token_mask: &Tensor,
        isolation_bias: Option<&Tensor>,
    ) -> Result<Tensor> {
        let (batch, tokens, model_dim) = hidden.dims3()?;
        let (pair_batch, pair_i, pair_j, pair_dim) = pair.dims4()?;
        if pair_batch != batch || pair_i != tokens || pair_j != tokens || pair_dim != self.pair_dim
        {
            candle_core::bail!("foundation pair-conditioned attention shape mismatch");
        }

        let hidden = hidden.contiguous()?;
        let q = self
            .query
            .forward(&hidden)?
            .reshape((batch, tokens, self.num_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let k = self
            .key
            .forward(&hidden)?
            .reshape((batch, tokens, self.num_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let v = self
            .value
            .forward(&hidden)?
            .reshape((batch, tokens, self.num_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let mut scores = q
            .matmul(&k.transpose(2, 3)?.contiguous()?)?
            .affine(1.0 / (self.head_dim as f64).sqrt(), 0.0)?;

        let pair_flat = pair
            .reshape((batch * tokens * tokens, pair_dim))?
            .contiguous()?;
        let mut per_head = Vec::with_capacity(self.num_heads);
        for projection in &self.pair_bias_heads {
            per_head.push(
                projection
                    .forward(&pair_flat)?
                    .reshape((batch, tokens, tokens))?
                    .unsqueeze(1)?,
            );
        }
        let refs = per_head.iter().collect::<Vec<_>>();
        let pair_bias = Tensor::cat(&refs, 1)?;
        scores = (scores + pair_bias)?;

        let key_mask = token_mask
            .affine(-1.0, 1.0)?
            .affine(-10_000.0, 0.0)?
            .unsqueeze(1)?
            .unsqueeze(1)?
            .broadcast_as((batch, self.num_heads, tokens, tokens))?;
        let mut scores = (scores + key_mask)?;
        if let Some(bias) = isolation_bias {
            scores = scores.broadcast_add(bias)?;
        }
        let probabilities = ops::softmax(&scores, D::Minus1)?;
        let context = probabilities
            .matmul(&v)?
            .transpose(1, 2)?
            .reshape((batch, tokens, model_dim))?
            .contiguous()?;
        let output = self.output.forward(&context)?;
        let query_mask = token_mask
            .unsqueeze(2)?
            .broadcast_as((batch, tokens, model_dim))?;
        output.broadcast_mul(&query_mask)
    }
}

#[derive(Clone)]
struct ResiduePairInteractionBlock {
    residue_attention_norm: LayerNorm,
    pair_attention_norm: LayerNorm,
    attention: PairConditionedSelfAttention,
    residue_to_pair_norm: LayerNorm,
    pair_update_left: Linear,
    pair_update_right: Linear,
    pair_update_out: Linear,
    pair_transition_norm: LayerNorm,
    pair_transition_in: Linear,
    pair_transition_out: Linear,
    residue_transition_norm: LayerNorm,
    residue_transition_in: Linear,
    residue_transition_out: Linear,
    dropout: Dropout,
    model_dim: usize,
    pair_dim: usize,
}

impl ResiduePairInteractionBlock {
    fn new(config: &Config, vb: VarBuilder<'_>) -> Result<Self> {
        Ok(Self {
            residue_attention_norm: LayerNorm::new(
                config.model_dim,
                1e-5,
                vb.pp("residue_attention_norm"),
            )?,
            pair_attention_norm: LayerNorm::new(
                config.pair_dim(),
                1e-5,
                vb.pp("pair_attention_norm"),
            )?,
            attention: PairConditionedSelfAttention::new(
                config.model_dim,
                config.num_attention_heads,
                config.pair_dim(),
                vb.pp("attention"),
            )?,
            residue_to_pair_norm: LayerNorm::new(
                config.model_dim,
                1e-5,
                vb.pp("residue_to_pair_norm"),
            )?,
            pair_update_left: nn::linear(
                config.model_dim,
                config.pair_dim(),
                vb.pp("pair_update_left"),
            )?,
            pair_update_right: nn::linear(
                config.model_dim,
                config.pair_dim(),
                vb.pp("pair_update_right"),
            )?,
            pair_update_out: nn::linear(
                config.pair_dim(),
                config.pair_dim(),
                vb.pp("pair_update_out"),
            )?,
            pair_transition_norm: LayerNorm::new(
                config.pair_dim(),
                1e-5,
                vb.pp("pair_transition_norm"),
            )?,
            pair_transition_in: nn::linear(
                config.pair_dim(),
                config.pair_ff_dim(),
                vb.pp("pair_transition_in"),
            )?,
            pair_transition_out: nn::linear(
                config.pair_ff_dim(),
                config.pair_dim(),
                vb.pp("pair_transition_out"),
            )?,
            residue_transition_norm: LayerNorm::new(
                config.model_dim,
                1e-5,
                vb.pp("residue_transition_norm"),
            )?,
            residue_transition_in: nn::linear(
                config.model_dim,
                config.transformer_ff_dim,
                vb.pp("residue_transition_in"),
            )?,
            residue_transition_out: nn::linear(
                config.transformer_ff_dim,
                config.model_dim,
                vb.pp("residue_transition_out"),
            )?,
            dropout: Dropout::new(config.dropout),
            model_dim: config.model_dim,
            pair_dim: config.pair_dim(),
        })
    }

    fn forward_t(
        &self,
        hidden: &Tensor,
        pair: &Tensor,
        token_mask: &Tensor,
        pair_mask: &Tensor,
        isolation_bias: Option<&Tensor>,
        train: bool,
    ) -> Result<(Tensor, Tensor)> {
        let (batch, tokens, model_dim) = hidden.dims3()?;
        if model_dim != self.model_dim {
            candle_core::bail!("foundation residue-pair block residue width mismatch");
        }
        let (_, pair_i, pair_j, pair_dim) = pair.dims4()?;
        if pair_i != tokens || pair_j != tokens || pair_dim != self.pair_dim {
            candle_core::bail!("foundation residue-pair block pair shape mismatch");
        }

        let normalized_hidden = self.residue_attention_norm.forward(hidden)?;
        let normalized_pair = self.pair_attention_norm.forward(pair)?;
        let attention = self.attention.forward(
            &normalized_hidden,
            &normalized_pair,
            token_mask,
            isolation_bias,
        )?;
        let mut hidden = (hidden + self.dropout.forward_t(&attention, train)?)?;
        hidden = mask_token_state(&hidden, token_mask)?;

        let normalized_hidden = self.residue_to_pair_norm.forward(&hidden)?.contiguous()?;
        let left = self
            .pair_update_left
            .forward(&normalized_hidden)?
            .unsqueeze(2)?
            .broadcast_as((batch, tokens, tokens, pair_dim))?;
        let right = self
            .pair_update_right
            .forward(&normalized_hidden)?
            .unsqueeze(1)?
            .broadcast_as((batch, tokens, tokens, pair_dim))?;
        let product = left.broadcast_mul(&right)?;
        let residue_pair = ((&left + &right)? + product)?.relu()?;
        let pair_update = self
            .pair_update_out
            .forward(
                &residue_pair
                    .reshape((batch * tokens * tokens, pair_dim))?
                    .contiguous()?,
            )?
            .reshape((batch, tokens, tokens, pair_dim))?;
        let mut pair = (pair + self.dropout.forward_t(&pair_update, train)?)?;
        pair = mask_pair_state(&pair, pair_mask)?;

        let normalized_pair = self.pair_transition_norm.forward(&pair)?;
        let flat = normalized_pair
            .reshape((batch * tokens * tokens, pair_dim))?
            .contiguous()?;
        let pair_transition = self.pair_transition_in.forward(&flat)?.relu()?;
        let pair_transition = self
            .pair_transition_out
            .forward(&pair_transition)?
            .reshape((batch, tokens, tokens, pair_dim))?;
        pair = (&pair + self.dropout.forward_t(&pair_transition, train)?)?;
        pair = mask_pair_state(&pair, pair_mask)?;

        let normalized_hidden = self
            .residue_transition_norm
            .forward(&hidden)?
            .contiguous()?;
        let residue_transition = self
            .residue_transition_in
            .forward(&normalized_hidden)?
            .relu()?;
        let residue_transition = self.residue_transition_out.forward(&residue_transition)?;
        hidden = (&hidden + self.dropout.forward_t(&residue_transition, train)?)?;
        hidden = mask_token_state(&hidden, token_mask)?;

        Ok((hidden, pair))
    }

    fn forward_parity_t(
        &self,
        hidden: &Tensor,
        pair: &Tensor,
        token_mask: &Tensor,
        pair_mask: &Tensor,
        isolation_bias: Option<&Tensor>,
    ) -> Result<(Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)> {
        let (batch, tokens, _model_dim) = hidden.dims3()?;
        let attention_norm_hidden = self.residue_attention_norm.forward(hidden)?;
        let attention_norm_pair = self.pair_attention_norm.forward(pair)?;
        let attention = self.attention.forward(
            &attention_norm_hidden,
            &attention_norm_pair,
            token_mask,
            isolation_bias,
        )?;
        let mut hidden_after_attention = (hidden + &attention)?;
        hidden_after_attention = mask_token_state(&hidden_after_attention, token_mask)?;

        let normalized_hidden = self
            .residue_to_pair_norm
            .forward(&hidden_after_attention)?
            .contiguous()?;
        let left = self
            .pair_update_left
            .forward(&normalized_hidden)?
            .unsqueeze(2)?
            .broadcast_as((batch, tokens, tokens, self.pair_dim))?;
        let right = self
            .pair_update_right
            .forward(&normalized_hidden)?
            .unsqueeze(1)?
            .broadcast_as((batch, tokens, tokens, self.pair_dim))?;
        let residue_pair = ((&left + &right)? + left.broadcast_mul(&right)?)?.relu()?;
        let pair_update = self
            .pair_update_out
            .forward(
                &residue_pair
                    .reshape((batch * tokens * tokens, self.pair_dim))?
                    .contiguous()?,
            )?
            .reshape((batch, tokens, tokens, self.pair_dim))?;
        let pair_after_update = mask_pair_state(&(pair + &pair_update)?, pair_mask)?;

        let normalized_pair = self.pair_transition_norm.forward(&pair_after_update)?;
        let pair_transition = self
            .pair_transition_in
            .forward(
                &normalized_pair
                    .reshape((batch * tokens * tokens, self.pair_dim))?
                    .contiguous()?,
            )?
            .relu()?;
        let pair_transition = self
            .pair_transition_out
            .forward(&pair_transition)?
            .reshape((batch, tokens, tokens, self.pair_dim))?;
        let pair_after_transition =
            mask_pair_state(&(pair_after_update.clone() + pair_transition)?, pair_mask)?;

        let normalized_hidden = self
            .residue_transition_norm
            .forward(&hidden_after_attention)?
            .contiguous()?;
        let residue_transition = self
            .residue_transition_in
            .forward(&normalized_hidden)?
            .relu()?;
        let residue_transition = self.residue_transition_out.forward(&residue_transition)?;
        let hidden_after_residue_transition =
            mask_token_state(&(&hidden_after_attention + residue_transition)?, token_mask)?;

        Ok((
            attention_norm_hidden,
            attention_norm_pair,
            attention,
            hidden_after_attention,
            pair_after_update,
            pair_after_transition,
            hidden_after_residue_transition,
        ))
    }
}

#[derive(Clone)]
/// Native residue representation used by the production pair encoder.
///
/// The embedding/norm boundary is intentionally narrow: residue ids select
/// `sequence.residue_embedding` with 21 entries, a deterministic position id
/// range selects `sequence.position_embedding`, and their sum with the local
/// chemistry features is normalized by `sequence.input_norm`. This is the
/// native input slice only, not a claim of parity with a complete external
/// model. Positions currently use the fixed initializer `[0, 1, ..., L - 1]`
/// for every batch item, where `L` is `max_sequence_len`.
struct ProductionPairEncoder {
    config: Config,
    atom_input: Linear,
    graph_layers: Vec<GraphMessageLayer>,
    graph_to_residue: Linear,
    chemistry_to_residue: Linear,
    residue_embedding: Embedding,
    position_embedding: Embedding,
    residue_input_norm: LayerNorm,
    task_embedding: Embedding,
    ccs_context_projection: Linear,
    task_instrument_embedding: InstrumentContextEmbedding,
    ms2_context_projection: Linear,
    pair_left: Linear,
    pair_right: Linear,
    pair_chemistry_left: Linear,
    pair_chemistry_right: Linear,
    pair_relative_projection: Linear,
    pair_input_norm: LayerNorm,
    interaction_blocks: Vec<ResiduePairInteractionBlock>,
    residue_output_norm: LayerNorm,
}

impl ProductionPairEncoder {
    fn new(config: Config, vb: VarBuilder<'_>) -> Result<Self> {
        config.validate().map_err(candle_core::Error::Msg)?;
        let atom_input = nn::linear(
            ATOM_FEATURE_DIM,
            config.graph_hidden_dim,
            vb.pp("chemistry.atom_input"),
        )?;
        let graph_layers = (0..config.graph_layers)
            .map(|layer| {
                GraphMessageLayer::new(
                    config.graph_hidden_dim,
                    vb.pp(format!("chemistry.graph.{layer}")),
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let graph_to_residue = nn::linear(
            config.graph_hidden_dim,
            config.model_dim,
            vb.pp("chemistry.graph_to_residue"),
        )?;
        let chemistry_to_residue = nn::linear(
            ATOM_FEATURE_DIM,
            config.model_dim,
            vb.pp("chemistry.raw_to_residue"),
        )?;
        let residue_embedding =
            nn::embedding(21, config.model_dim, vb.pp("sequence.residue_embedding"))?;
        let position_embedding = nn::embedding(
            config.max_sequence_len,
            config.model_dim,
            vb.pp("sequence.position_embedding"),
        )?;
        let residue_input_norm =
            LayerNorm::new(config.model_dim, 1e-5, vb.pp("sequence.input_norm"))?;
        let task_embedding = nn::embedding(TASK_COUNT, config.model_dim, vb.pp("task.embedding"))?;
        let ccs_context_projection = nn::linear(
            CCS_TASK_CONTEXT_DIM,
            config.model_dim,
            vb.pp("task.ccs_context"),
        )?;
        let task_instrument_embedding = InstrumentContextEmbedding::new(
            config.instrument_vocab_size,
            MS2_TASK_INSTRUMENT_DIM,
            config.instrument_context.as_ref(),
            vb.pp("task.ms2_instrument_embedding"),
        )?;
        let ms2_context_projection = nn::linear(
            MS2_TASK_INSTRUMENT_DIM + MS2_TASK_CONTEXT_SCALAR_DIM,
            config.model_dim,
            vb.pp("task.ms2_context"),
        )?;
        let pair_left = nn::linear(config.model_dim, config.pair_dim(), vb.pp("pair.init_left"))?;
        let pair_right = nn::linear(
            config.model_dim,
            config.pair_dim(),
            vb.pp("pair.init_right"),
        )?;
        let pair_chemistry_left = nn::linear(
            ATOM_FEATURE_DIM,
            config.pair_dim(),
            vb.pp("pair.chemistry_left"),
        )?;
        let pair_chemistry_right = nn::linear(
            ATOM_FEATURE_DIM,
            config.pair_dim(),
            vb.pp("pair.chemistry_right"),
        )?;
        let pair_relative_projection = nn::linear(
            RELATIVE_FEATURE_DIM,
            config.pair_dim(),
            vb.pp("pair.relative_projection"),
        )?;
        let pair_input_norm = LayerNorm::new(config.pair_dim(), 1e-5, vb.pp("pair.input_norm"))?;
        let interaction_blocks = (0..config.transformer_layers)
            .map(|block| {
                ResiduePairInteractionBlock::new(&config, vb.pp(format!("interaction.{block}")))
            })
            .collect::<Result<Vec<_>>>()?;
        let residue_output_norm =
            LayerNorm::new(config.model_dim, 1e-5, vb.pp("output.residue_norm"))?;

        Ok(Self {
            config,
            atom_input,
            graph_layers,
            graph_to_residue,
            chemistry_to_residue,
            residue_embedding,
            position_embedding,
            residue_input_norm,
            task_embedding,
            ccs_context_projection,
            task_instrument_embedding,
            ms2_context_projection,
            pair_left,
            pair_right,
            pair_chemistry_left,
            pair_chemistry_right,
            pair_relative_projection,
            pair_input_norm,
            interaction_blocks,
            residue_output_norm,
        })
    }

    fn forward_t(
        &self,
        batch: &FoundationBatch,
        context: &PrecursorContextBatch,
        train: bool,
    ) -> Result<PairRepresentation> {
        let (batch_size, sequence_len, _, feature_dim) = batch.atom_features.dims4()?;
        // Width-agnostic: the encoder runs at any width up to its configured
        // maximum. Cropping padding away is numerically identical to running at
        // full width because (a) padding keys are masked with -10000 before the
        // attention softmax (zero weight), (b) pair states mask padding after
        // every update, and (c) relative-position features normalize by the
        // fixed training width, not the cropped width. See the
        // `pair_encoder_is_width_invariant` distill test.
        if sequence_len > self.config.max_sequence_len {
            candle_core::bail!(
                "foundation pair encoder expected sequence width at most {}, got {}",
                self.config.max_sequence_len,
                sequence_len
            );
        }
        if feature_dim != ATOM_FEATURE_DIM {
            candle_core::bail!(
                "foundation pair encoder atom feature mismatch: expected {}, got {}",
                ATOM_FEATURE_DIM,
                feature_dim
            );
        }

        let chemistry_targets = mean_raw_chemistry(batch)?;
        let mut residues = self.encode_residues(batch, &chemistry_targets)?;
        residues = mask_token_state(&residues, &batch.residue_mask)?;
        let task_tokens = self.contextual_task_tokens(batch_size, context)?;
        let mut hidden = Tensor::cat(&[&task_tokens, &residues], 1)?.contiguous()?;
        let task_mask = Tensor::ones((batch_size, TASK_COUNT), DType::F32, hidden.device())?;
        let token_mask = Tensor::cat(&[&task_mask, &batch.residue_mask], 1)?;
        let pair_mask = token_mask
            .unsqueeze(2)?
            .broadcast_mul(&token_mask.unsqueeze(1)?)?;
        let mut pair = self.initialize_pair_state(&hidden, &chemistry_targets, &pair_mask)?;
        let isolation_bias =
            self.context_isolation_bias(TASK_COUNT + sequence_len, hidden.device())?;
        for block in &self.interaction_blocks {
            (hidden, pair) = block.forward_t(
                &hidden,
                &pair,
                &token_mask,
                &pair_mask,
                isolation_bias.as_ref(),
                train,
            )?;
        }
        hidden = self.residue_output_norm.forward(&hidden)?;
        hidden = mask_token_state(&hidden, &token_mask)?;

        let rt_embedding = hidden.narrow(1, TASK_RT, 1)?.squeeze(1)?.contiguous()?;
        let ccs_embedding = hidden.narrow(1, TASK_CCS, 1)?.squeeze(1)?.contiguous()?;
        let ms2_embedding = hidden.narrow(1, TASK_MS2, 1)?.squeeze(1)?.contiguous()?;
        let global_embedding = hidden.narrow(1, TASK_GLOBAL, 1)?.squeeze(1)?.contiguous()?;
        let residue_embeddings = hidden
            .narrow(1, TASK_COUNT, sequence_len)?
            .contiguous()?;

        Ok(PairRepresentation {
            foundation: Output {
                residue_embeddings,
                peptide_embedding: global_embedding,
                residue_mask: batch.residue_mask.clone(),
                chemistry_targets,
            },
            rt_embedding,
            ccs_embedding,
            ms2_embedding,
            pair_embeddings: pair,
        })
    }

    /// Additive `[T, T]` attention bias that keeps precursor context out of the shared trunk.
    ///
    /// Returns `None` unless `charge_invariant_rt` is set. Otherwise every query except the
    /// CCS and MS2 task tokens gets `-10000` on the CCS and MS2 keys. Pair updates are
    /// strictly per `(i, j)`, so this mask alone keeps the RT token, global token, residue
    /// tokens and their pair rows free of charge, m/z, NCE and instrument.
    fn context_isolation_bias(
        &self,
        tokens: usize,
        device: &candle_core::Device,
    ) -> Result<Option<Tensor>> {
        if !self.config.charge_invariant_rt && !self.config.acquisition_invariant_ccs {
            return Ok(None);
        }
        Tensor::from_vec(
            isolation_bias_values(
                tokens,
                self.config.charge_invariant_rt,
                self.config.acquisition_invariant_ccs,
            ),
            (tokens, tokens),
            device,
        )
        .map(Some)
    }

    fn encode_residues(
        &self,
        batch: &FoundationBatch,
        chemistry_targets: &Tensor,
    ) -> Result<Tensor> {
        let (batch_size, sequence_len, atom_count, feature_dim) = batch.atom_features.dims4()?;
        let graph_count = batch_size * sequence_len;
        let atoms = batch
            .atom_features
            .reshape((graph_count, atom_count, feature_dim))?;
        let adjacency = batch
            .adjacency
            .reshape((graph_count, atom_count, atom_count))?;
        let atom_mask = batch.atom_mask.reshape((graph_count, atom_count))?;
        let mut hidden = self.atom_input.forward(&atoms)?;
        hidden = hidden.broadcast_mul(&atom_mask.unsqueeze(2)?.broadcast_as((
            graph_count,
            atom_count,
            self.config.graph_hidden_dim,
        ))?)?;
        for layer in &self.graph_layers {
            hidden = layer.forward(&hidden, &adjacency, &atom_mask)?;
        }
        let atom_sum = hidden.sum(1)?;
        let atom_denominator = atom_mask.sum(1)?.clamp(1.0, f64::INFINITY)?.unsqueeze(1)?;
        let graph_residue = self
            .graph_to_residue
            .forward(&atom_sum.broadcast_div(&atom_denominator)?)?
            .reshape((batch_size, sequence_len, self.config.model_dim))?;
        let raw_chemistry = self.chemistry_to_residue.forward(chemistry_targets)?;
        // Boundary of this native slice: residue_ids are the only learned
        // sequence identity input. Position ids are fixed per sequence width;
        // this deliberately does not expose full-model positional input parity.
        let identity = self.residue_embedding.forward(&batch.residue_ids)?;
        let positions: Vec<u32> = (0..sequence_len as u32).collect();
        let position_ids = Tensor::from_vec(positions, sequence_len, batch.residue_ids.device())?
            .to_dtype(DType::U32)?;
        let position = self
            .position_embedding
            .forward(&position_ids)?
            .unsqueeze(0)?
            .broadcast_as((batch_size, sequence_len, self.config.model_dim))?;
        let residue = ((graph_residue + raw_chemistry)? + identity)?;
        self.residue_input_norm.forward(&(residue + position)?)
    }

    fn contextual_task_tokens(
        &self,
        batch_size: usize,
        context: &PrecursorContextBatch,
    ) -> Result<Tensor> {
        let device = context.charge.device();
        let ids = Tensor::from_vec(
            vec![
                TASK_RT as u32,
                TASK_CCS as u32,
                TASK_MS2 as u32,
                TASK_GLOBAL as u32,
            ],
            TASK_COUNT,
            device,
        )?
        .to_dtype(DType::U32)?;
        let tasks = self
            .task_embedding
            .forward(&ids)?
            .unsqueeze(0)?
            .broadcast_as((batch_size, TASK_COUNT, self.config.model_dim))?;

        let known_charge = context.charge.broadcast_mul(&context.charge_present)?;
        let known_mz = context
            .precursor_mz
            .broadcast_mul(&context.precursor_mz_present)?;
        let physical_present = context
            .charge_present
            .broadcast_mul(&context.precursor_mz_present)?;
        let neutral_mass_proxy = known_charge
            .broadcast_mul(&known_mz)?
            .broadcast_mul(&physical_present)?;
        let ccs_context = Tensor::cat(
            &[
                &known_charge.affine(1.0 / 6.0, 0.0)?.unsqueeze(1)?,
                &context.charge_present.unsqueeze(1)?,
                &known_mz.affine(1.0 / 1000.0, 0.0)?.unsqueeze(1)?,
                &context.precursor_mz_present.unsqueeze(1)?,
                &neutral_mass_proxy.affine(1.0 / 3000.0, 0.0)?.unsqueeze(1)?,
                &physical_present.unsqueeze(1)?,
            ],
            1,
        )?;
        let ccs_context = self
            .ccs_context_projection
            .forward(&ccs_context)?
            .unsqueeze(1)?;

        let instrument = self
            .task_instrument_embedding
            .forward(&context.instrument_ids)?;
        let ms2_scalars = Tensor::cat(
            &[
                &known_charge.affine(1.0 / 6.0, 0.0)?.unsqueeze(1)?,
                &context.charge_present.unsqueeze(1)?,
                &context.nce.affine(1.0 / 100.0, 0.0)?.unsqueeze(1)?,
                &context.nce_present.unsqueeze(1)?,
                &context.instrument_present.unsqueeze(1)?,
            ],
            1,
        )?;
        let ms2_context = self
            .ms2_context_projection
            .forward(&Tensor::cat(&[&instrument, &ms2_scalars], 1)?)?
            .unsqueeze(1)?;

        let rt = tasks.narrow(1, TASK_RT, 1)?;
        // Decoupled geometry: when `context_free_ccs_trunk` is set the CCS token carries no
        // acquisition context, so the shared pair trunk computes a context-free (cacheable) CCS
        // geometry embedding; charge is re-injected downstream in the cheap CCS head.
        let ccs = if self.config.context_free_ccs_trunk {
            tasks.narrow(1, TASK_CCS, 1)?
        } else {
            (tasks.narrow(1, TASK_CCS, 1)? + ccs_context)?
        };
        let ms2 = (tasks.narrow(1, TASK_MS2, 1)? + ms2_context)?;
        let global = tasks.narrow(1, TASK_GLOBAL, 1)?;
        Tensor::cat(&[&rt, &ccs, &ms2, &global], 1)
    }

    fn initialize_pair_state(
        &self,
        hidden: &Tensor,
        chemistry_targets: &Tensor,
        pair_mask: &Tensor,
    ) -> Result<Tensor> {
        let (batch, tokens, _) = hidden.dims3()?;
        // Derive the residue count from the actual hidden width so the pair grid
        // matches the (possibly cropped) batch width.
        let sequence = tokens - TASK_COUNT;
        let hidden = hidden.contiguous()?;
        let left = self
            .pair_left
            .forward(&hidden)?
            .unsqueeze(2)?
            .broadcast_as((batch, tokens, tokens, self.config.pair_dim()))?;
        let right = self
            .pair_right
            .forward(&hidden)?
            .unsqueeze(1)?
            .broadcast_as((batch, tokens, tokens, self.config.pair_dim()))?;

        let chemistry_left = self.pair_chemistry_left.forward(chemistry_targets)?;
        let chemistry_right = self.pair_chemistry_right.forward(chemistry_targets)?;
        let task_zeros = Tensor::zeros(
            (batch, TASK_COUNT, self.config.pair_dim()),
            DType::F32,
            hidden.device(),
        )?;
        let chemistry_left = Tensor::cat(&[&task_zeros, &chemistry_left], 1)?
            .unsqueeze(2)?
            .broadcast_as((batch, tokens, tokens, self.config.pair_dim()))?;
        let chemistry_right = Tensor::cat(&[&task_zeros, &chemistry_right], 1)?
            .unsqueeze(1)?
            .broadcast_as((batch, tokens, tokens, self.config.pair_dim()))?;

        // Normalize relative positions by the fixed training width, not the
        // cropped width, so a residue pair (i, j) yields identical features at
        // any batch width.
        let relative =
            relative_pair_features(sequence, self.config.max_sequence_len, hidden.device())?;
        let relative = self
            .pair_relative_projection
            .forward(
                &relative
                    .reshape((tokens * tokens, RELATIVE_FEATURE_DIM))?
                    .contiguous()?,
            )?
            .reshape((1, tokens, tokens, self.config.pair_dim()))?
            .broadcast_as((batch, tokens, tokens, self.config.pair_dim()))?;
        let pair = (((left + right)? + chemistry_left)? + chemistry_right)?;
        let pair = self.pair_input_norm.forward(&(pair + relative)?)?;
        mask_pair_state(&pair, pair_mask)
    }
}

#[derive(Clone)]
struct NativeRtSpecialist {
    hidden: Linear,
    bottleneck: Linear,
    output: Linear,
}

impl NativeRtSpecialist {
    fn new(model_dim: usize, hidden: usize, bottleneck: usize, vb: VarBuilder<'_>) -> Result<Self> {
        Ok(Self {
            hidden: nn::linear(2 * model_dim + 6, hidden, vb.pp("hidden"))?,
            bottleneck: nn::linear(hidden, bottleneck, vb.pp("bottleneck"))?,
            output: nn::linear(bottleneck, 1, vb.pp("output"))?,
        })
    }

    fn forward(
        &self,
        representation: &PairRepresentation,
        context: &PrecursorContextBatch,
        charge_invariant: bool,
    ) -> Result<Tensor> {
        let scalar = specialist_scalar_context(context)?;
        // Charge-invariant RT sees the all-absent context: zero values and zero presence flags.
        let scalar = if charge_invariant {
            scalar.zeros_like()?
        } else {
            scalar
        };
        let features = Tensor::cat(
            &[
                &representation.rt_embedding,
                &representation.foundation.peptide_embedding,
                &scalar,
            ],
            1,
        )?;
        let hidden = self.hidden.forward(&features)?.relu()?;
        let hidden = self.bottleneck.forward(&hidden)?.relu()?;
        self.output.forward(&hidden)
    }
}

#[derive(Clone)]
struct NativeMs2Specialist {
    instrument_embedding: InstrumentContextEmbedding,
    context_projection: Linear,
    input_norm: LayerNorm,
    context_blocks: Vec<PeptideTransformerBlock>,
    fragment_blocks: Vec<PeptideTransformerBlock>,
    fragment_projection: Linear,
    presence_head: Linear,
    intensity_head: Linear,
    // Optional source-proven v0.51-style gate. Old MS2-only specialist
    // checkpoints do not instantiate this parameter.
    blend_gate: Option<Linear>,
    // Opt-in (`ms2_fragment_tokens`) v0.51-style per-(cleavage, channel) tokens.
    fragment_tokens: Option<Ms2FragmentTokenHead>,
    model_dim: usize,
    channels: usize,
}

/// Opt-in per-fragment token head (v0.51 idea, rebuilt on production tensors).
///
/// Each cleavage token is expanded into `channels` tokens. A learned channel
/// embedding encodes ion series and fragment charge, because both are fixed per
/// channel (channels 0-3: b1+, b2+, y1+, y2+; 4-7: neutral-loss series). A precursor
/// charge embedding is added, so the decoder can learn charge-state rules such as
/// "no 2+ fragments from a 1+ precursor". One transformer block then mixes all
/// fragment tokens of a peptide, and 1-output heads give presence and intensity.
#[derive(Clone)]
struct Ms2FragmentTokenHead {
    channel_embedding: Embedding,
    precursor_charge_embedding: Embedding,
    norm: LayerNorm,
    block: PeptideTransformerBlock,
    presence_head: Linear,
    intensity_head: Linear,
    blend_gate: Option<Linear>,
}

/// Precursor-charge classes for the fragment-token head: 0 = unknown, 1..=6, 7 = 7+.
const MS2_TOKEN_PRECURSOR_CHARGE_CLASSES: usize = 8;

impl Ms2FragmentTokenHead {
    fn new(config: &Config, residual_blend: bool, vb: VarBuilder<'_>) -> Result<Self> {
        let d = config.model_dim;
        Ok(Self {
            channel_embedding: nn::embedding(
                config.ms2_fragment_channels,
                d,
                vb.pp("channel_embedding"),
            )?,
            precursor_charge_embedding: nn::embedding(
                MS2_TOKEN_PRECURSOR_CHARGE_CLASSES,
                d,
                vb.pp("precursor_charge_embedding"),
            )?,
            norm: LayerNorm::new(d, 1e-5, vb.pp("norm"))?,
            block: PeptideTransformerBlock::new(
                d,
                config.num_attention_heads,
                config.transformer_ff_dim,
                config.dropout,
                vb.pp("transformer"),
            )?,
            presence_head: nn::linear(d, 1, vb.pp("presence"))?,
            intensity_head: nn::linear(d, 1, vb.pp("intensity"))?,
            blend_gate: residual_blend
                .then(|| zero_initialized_ms2_blend_gate(d, 1, vb.pp("blend_gate")))
                .transpose()?,
        })
    }

    /// `tokens` [B, C, D] (one per cleavage) -> (factorized [B, C, K], hidden [B, C*K, D]).
    fn forward_t(
        &self,
        tokens: &Tensor,
        cleavage_mask: &Tensor,
        context: &PrecursorContextBatch,
        activation: super::config::Ms2OutputActivation,
        channels: usize,
        train: bool,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        let (batch, cleavages, d) = tokens.dims3()?;
        let device = tokens.device();
        let channel_ids = Tensor::arange(0u32, channels as u32, device)?;
        let channel = self
            .channel_embedding
            .forward(&channel_ids)?
            .reshape((1, 1, channels, d))?;
        // Charge is a float tensor (0 = unknown); round and clamp to the class range.
        let charge_ids = context
            .charge
            .round()?
            .clamp(0.0, (MS2_TOKEN_PRECURSOR_CHARGE_CLASSES - 1) as f64)?
            .to_dtype(candle_core::DType::U32)?;
        let charge = self
            .precursor_charge_embedding
            .forward(&charge_ids)?
            .reshape((batch, 1, 1, d))?;
        let expanded = tokens
            .unsqueeze(2)?
            .broadcast_as((batch, cleavages, channels, d))?
            .broadcast_add(&channel)?
            .broadcast_add(&charge)?;
        let flat = self
            .norm
            .forward(&expanded.reshape((batch, cleavages * channels, d))?)?;
        let token_mask = cleavage_mask
            .unsqueeze(2)?
            .broadcast_as((batch, cleavages, channels))?
            .reshape((batch, cleavages * channels))?
            .contiguous()?;
        let hidden = self.block.forward_t(&flat, &token_mask, train)?;
        let presence = ops::sigmoid(&self.presence_head.forward(&hidden)?)?;
        let positive =
            apply_ms2_output_activation(&self.intensity_head.forward(&hidden)?, activation)?;
        let factorized = presence
            .broadcast_mul(&positive)?
            .reshape((batch, cleavages, channels))?;
        Ok((factorized, hidden, token_mask))
    }

    /// Per-fragment signed blend with the base MS2 surface (zero gate = exact base).
    fn blend(&self, base: &Tensor, factorized: &Tensor, hidden: &Tensor) -> Result<Tensor> {
        let gate = self.blend_gate.as_ref().ok_or_else(|| {
            candle_core::Error::Msg("MS2 baseline supplied without a blend gate".into())
        })?;
        let (batch, cleavages, channels) = factorized.dims3()?;
        let g = ops::sigmoid(&gate.forward(hidden)?)?
            .affine(2.0, -1.0)?
            .reshape((batch, cleavages, channels))?;
        (base + g.broadcast_mul(&(factorized - base)?)?)?.relu()
    }
}

impl NativeMs2Specialist {
    fn new(
        config: &Config,
        residual_blend: bool,
        fragment_tokens: bool,
        context_layers: usize,
        fragment_layers: usize,
        vb: VarBuilder<'_>,
    ) -> Result<Self> {
        let context_blocks = (0..context_layers)
            .map(|index| {
                PeptideTransformerBlock::new(
                    config.model_dim,
                    config.num_attention_heads,
                    config.transformer_ff_dim,
                    config.dropout,
                    vb.pp(format!("context_transformer.{index}")),
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let fragment_blocks = (0..fragment_layers)
            .map(|index| {
                PeptideTransformerBlock::new(
                    config.model_dim,
                    config.num_attention_heads,
                    config.transformer_ff_dim,
                    config.dropout,
                    vb.pp(format!("fragment_transformer.{index}")),
                )
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            instrument_embedding: InstrumentContextEmbedding::new(
                config.instrument_vocab_size,
                32,
                config.instrument_context.as_ref(),
                vb.pp("instrument_embedding"),
            )?,
            context_projection: nn::linear(38, config.model_dim, vb.pp("context_projection"))?,
            input_norm: LayerNorm::new(config.model_dim, 1e-5, vb.pp("input_norm"))?,
            context_blocks,
            fragment_blocks,
            fragment_projection: nn::linear(
                3 * config.model_dim,
                config.model_dim,
                vb.pp("fragment_projection"),
            )?,
            presence_head: nn::linear(
                config.model_dim,
                config.ms2_fragment_channels,
                vb.pp("presence"),
            )?,
            intensity_head: nn::linear(
                config.model_dim,
                config.ms2_fragment_channels,
                vb.pp("intensity"),
            )?,
            blend_gate: (residual_blend && !fragment_tokens)
                .then(|| {
                    zero_initialized_ms2_blend_gate(
                        config.model_dim,
                        config.ms2_fragment_channels,
                        vb.pp("blend_gate"),
                    )
                })
                .transpose()?,
            fragment_tokens: fragment_tokens
                .then(|| {
                    Ms2FragmentTokenHead::new(config, residual_blend, vb.pp("fragment_tokens"))
                })
                .transpose()?,
            model_dim: config.model_dim,
            channels: config.ms2_fragment_channels,
        })
    }

    fn forward_t(
        &self,
        representation: &PairRepresentation,
        batch: &FoundationBatch,
        context: &PrecursorContextBatch,
        activation: super::config::Ms2OutputActivation,
        base_ms2: Option<&Tensor>,
        train: bool,
    ) -> Result<Tensor> {
        let (batch_size, sequence_len, model_dim) =
            representation.foundation.residue_embeddings.dims3()?;
        let instrument = self.instrument_embedding.forward(&context.instrument_ids)?;
        let scalar = specialist_scalar_context(context)?;
        let context_features = Tensor::cat(&[&instrument, &scalar], 1)?;
        let context_hidden = self.context_projection.forward(&context_features)?;
        let context_hidden =
            context_hidden
                .unsqueeze(1)?
                .broadcast_as((batch_size, sequence_len, model_dim))?;
        let mut residues = (&representation.foundation.residue_embeddings + &context_hidden)?;
        residues = self.input_norm.forward(&residues)?;
        residues = residues.broadcast_mul(&batch.residue_mask.unsqueeze(2)?.broadcast_as((
            batch_size,
            sequence_len,
            model_dim,
        ))?)?;
        for block in &self.context_blocks {
            residues = block.forward_t(&residues, &batch.residue_mask, train)?;
        }
        if sequence_len < 2 {
            candle_core::bail!("foundation contextual MS2 requires at least two residues");
        }
        let cleavages = sequence_len - 1;
        let left = residues.narrow(1, 0, cleavages)?;
        let right = residues.narrow(1, 1, cleavages)?;
        let task = representation.ms2_embedding.unsqueeze(1)?.broadcast_as((
            batch_size,
            cleavages,
            self.model_dim,
        ))?;
        let token_features = Tensor::cat(&[&left, &right, &task], 2)?.contiguous()?;
        let mut tokens = self
            .fragment_projection
            .forward(
                &token_features
                    .reshape((batch_size * cleavages, 3 * self.model_dim))?
                    .contiguous()?,
            )?
            .reshape((batch_size, cleavages, self.model_dim))?;
        let cleavage_mask = batch
            .residue_mask
            .narrow(1, 0, cleavages)?
            .broadcast_mul(&batch.residue_mask.narrow(1, 1, cleavages)?)?;
        for block in &self.fragment_blocks {
            tokens = block.forward_t(&tokens, &cleavage_mask, train)?;
        }
        if let Some(head) = &self.fragment_tokens {
            let (factorized, hidden, _) = head.forward_t(
                &tokens,
                &cleavage_mask,
                context,
                activation,
                self.channels,
                train,
            )?;
            let prediction = match base_ms2 {
                Some(base) => head.blend(base, &factorized, &hidden)?,
                None => factorized,
            };
            return prediction.broadcast_mul(&cleavage_mask.unsqueeze(2)?.broadcast_as((
                batch_size,
                cleavages,
                self.channels,
            ))?);
        }
        let presence_logits = self.presence_head.forward(&tokens)?;
        let intensity_logits = self.intensity_head.forward(&tokens)?;
        let presence = ops::sigmoid(&presence_logits)?;
        let positive = apply_ms2_output_activation(&intensity_logits, activation)?;
        let factorized = presence.broadcast_mul(&positive)?;
        let prediction = match base_ms2 {
            Some(base) => {
                let gate = match &self.blend_gate {
                    Some(gate) => gate,
                    None => {
                        candle_core::bail!("MS2 baseline supplied without a residual blend gate")
                    }
                };
                blend_native_ms2_with_base(base, &factorized, &tokens, gate)?
            }
            None => factorized,
        };
        prediction.broadcast_mul(&cleavage_mask.unsqueeze(2)?.broadcast_as((
            batch_size,
            cleavages,
            self.channels,
        ))?)
    }
}

/// Construct an exactly zero-starting v0.51-style fragment interpolation gate.
/// The native branch cannot erase the known-good pair-head MS2 prediction at
/// initialization. New gate variables exist only in the explicitly enabled mode.
fn zero_initialized_ms2_blend_gate(
    model_dim: usize,
    channels: usize,
    vb: VarBuilder<'_>,
) -> Result<Linear> {
    let weight = vb.get_with_hints((channels, model_dim), "weight", nn::Init::Const(0.0))?;
    let bias = vb.get_with_hints(channels, "bias", nn::Init::Const(0.0))?;
    Ok(Linear::new(weight, Some(bias)))
}

/// Historical v0.51 signed interpolation: gate == 0 at initialization, so the
/// output is exactly the stable pair-head baseline. The gate is differentiable,
/// permitting the contextual specialist to take over as it proves useful.
fn blend_native_ms2_with_base(
    base: &Tensor,
    factorized: &Tensor,
    tokens: &Tensor,
    blend_gate: &Linear,
) -> Result<Tensor> {
    if base.dims() != factorized.dims() {
        candle_core::bail!("native MS2 specialist and base MS2 shapes differ");
    }
    let gate = ops::sigmoid(&blend_gate.forward(tokens)?)?.affine(2.0, -1.0)?;
    let delta = (factorized - base)?;
    (base + gate.broadcast_mul(&delta)?)?.relu()
}

#[derive(Clone)]
struct PairAwareMobilitySpecialist {
    physics_projection: Linear,
    physics_pair_gate: Linear,
    mobility_to_residue_projection: Linear,
    residue_to_mobility_projection: Linear,
    residue_pair_projection: Linear,
    pair_global_projection: Linear,
    input_norm: LayerNorm,
    blocks: Vec<PeptideTransformerBlock>,
    hidden: Linear,
    bottleneck: Linear,
    output: Linear,
    conformation_proxy: Option<Linear>,
    /// Opt-in zero-initialized length/mass prior into the hidden layer (`mobility_length_mass`).
    length_mass: Option<Linear>,
    model_dim: usize,
    pair_dim: usize,
}

/// Number of explicit length/mass features for the opt-in CCS prior.
const MOBILITY_LENGTH_MASS_FEATURES: usize = 6;

impl PairAwareMobilitySpecialist {
    fn new(
        config: &Config,
        auxiliary_heads: bool,
        length_mass: bool,
        sizes: &SpecialistConfig,
        vb: VarBuilder<'_>,
    ) -> Result<Self> {
        let (hidden, bottleneck) = (sizes.mlp_hidden_dim, sizes.mlp_bottleneck_dim);
        let blocks = (0..sizes.mobility_layers)
            .map(|index| {
                PeptideTransformerBlock::new(
                    config.model_dim,
                    config.num_attention_heads,
                    config.transformer_ff_dim,
                    config.dropout,
                    vb.pp(format!("transformer.{index}")),
                )
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            physics_projection: nn::linear(6, config.model_dim, vb.pp("physics_projection"))?,
            physics_pair_gate: nn::linear(6, config.pair_dim(), vb.pp("physics_pair_gate"))?,
            mobility_to_residue_projection: nn::linear(
                config.pair_dim(),
                config.model_dim,
                vb.pp("mobility_to_residue"),
            )?,
            residue_to_mobility_projection: nn::linear(
                config.pair_dim(),
                config.model_dim,
                vb.pp("residue_to_mobility"),
            )?,
            residue_pair_projection: nn::linear(
                config.pair_dim(),
                config.model_dim,
                vb.pp("residue_pair"),
            )?,
            pair_global_projection: nn::linear(
                config.pair_dim(),
                config.model_dim,
                vb.pp("pair_global"),
            )?,
            input_norm: LayerNorm::new(config.model_dim, 1e-5, vb.pp("input_norm"))?,
            blocks,
            hidden: nn::linear(4 * config.model_dim + 6, hidden, vb.pp("hidden"))?,
            bottleneck: nn::linear(hidden, bottleneck, vb.pp("bottleneck"))?,
            output: nn::linear(bottleneck, 1, vb.pp("output"))?,
            conformation_proxy: auxiliary_heads
                .then(|| nn::linear(bottleneck, 14, vb.pp("conformation_proxy")))
                .transpose()?,
            length_mass: length_mass
                .then(|| {
                    // Exactly zero at initialization: the specialist starts as the historical one.
                    let weight = vb.get_with_hints(
                        (hidden, MOBILITY_LENGTH_MASS_FEATURES),
                        "length_mass.weight",
                        nn::Init::Const(0.0),
                    )?;
                    let bias =
                        vb.get_with_hints(hidden, "length_mass.bias", nn::Init::Const(0.0))?;
                    Ok::<_, candle_core::Error>(Linear::new(weight, Some(bias)))
                })
                .transpose()?,
            model_dim: config.model_dim,
            pair_dim: config.pair_dim(),
        })
    }

    /// `[batch, 6]` length/mass features: length/30, neutral-mass proxy/3000, sqrt(mass)/60,
    /// length x charge/120, and the charge and m/z presence flags. Mass uses the same
    /// charge x precursor m/z proxy as the CCS physics prior; it is zero when either is absent.
    fn length_mass_features(mask: &Tensor, context: &PrecursorContextBatch) -> Result<Tensor> {
        let length = mask.sum(1)?;
        let present = context
            .charge_present
            .broadcast_mul(&context.precursor_mz_present)?;
        let mass = context
            .precursor_mz
            .broadcast_mul(&context.charge)?
            .broadcast_mul(&present)?
            .clamp(0.0, f64::INFINITY)?;
        let charge = context.charge.broadcast_mul(&context.charge_present)?;
        Tensor::stack(
            &[
                length.affine(1.0 / 30.0, 0.0)?,
                mass.affine(1.0 / 3000.0, 0.0)?,
                mass.sqrt()?.affine(1.0 / 60.0, 0.0)?,
                length.broadcast_mul(&charge)?.affine(1.0 / 120.0, 0.0)?,
                context.charge_present.clone(),
                context.precursor_mz_present.clone(),
            ],
            1,
        )
    }

    fn forward_with_proxy_t(
        &self,
        representation: &PairRepresentation,
        context: &PrecursorContextBatch,
        train: bool,
        need_auxiliary: bool,
    ) -> Result<(Tensor, Option<Tensor>)> {
        let residues = &representation.foundation.residue_embeddings;
        let mask = &representation.foundation.residue_mask;
        let pair = &representation.pair_embeddings;
        let (batch, sequence, model_dim) = residues.dims3()?;
        let expected_tokens = TASK_COUNT + sequence;
        let (_, pair_left, pair_right, pair_dim) = pair.dims4()?;
        if model_dim != self.model_dim
            || pair_left != expected_tokens
            || pair_right != expected_tokens
            || pair_dim != self.pair_dim
        {
            candle_core::bail!("foundation pair-aware mobility specialist shape mismatch");
        }
        let mobility_to_residue = pair
            .narrow(1, TASK_CCS, 1)?
            .squeeze(1)?
            .narrow(1, TASK_COUNT, sequence)?
            .contiguous()?;
        let residue_to_mobility = pair
            .narrow(1, TASK_COUNT, sequence)?
            .narrow(2, TASK_CCS, 1)?
            .squeeze(2)?
            .contiguous()?;
        let residue_pair = pair
            .narrow(1, TASK_COUNT, sequence)?
            .narrow(2, TASK_COUNT, sequence)?
            .contiguous()?;
        let partner_count = mask
            .sum(1)?
            .clamp(1.0, f64::INFINITY)?
            .unsqueeze(1)?
            .unsqueeze(2)?;
        let pair_summary = residue_pair
            .sum(2)?
            .broadcast_div(&partner_count.broadcast_as((batch, sequence, 1))?)?
            .broadcast_mul(
                &mask
                    .unsqueeze(2)?
                    .broadcast_as((batch, sequence, pair_dim))?,
            )?;
        let physics = specialist_scalar_context(context)?;
        let gate = ops::sigmoid(&self.physics_pair_gate.forward(&physics)?)?
            .unsqueeze(1)?
            .broadcast_as((batch, sequence, pair_dim))?;
        let pair_summary = pair_summary.broadcast_mul(&gate)?;
        let mobility_out = self
            .mobility_to_residue_projection
            .forward(&mobility_to_residue.broadcast_mul(&gate)?.contiguous()?)?;
        let mobility_in = self
            .residue_to_mobility_projection
            .forward(&residue_to_mobility.broadcast_mul(&gate)?.contiguous()?)?;
        let pair_residue = self
            .residue_pair_projection
            .forward(&pair_summary.contiguous()?)?;
        let physics_residue = self
            .physics_projection
            .forward(&physics)?
            .unsqueeze(1)?
            .broadcast_as((batch, sequence, self.model_dim))?;
        let mut hidden = (((residues + &pair_residue)? + &mobility_out)? + &mobility_in)?;
        hidden = (hidden + physics_residue)?;
        hidden = self.input_norm.forward(&hidden)?;
        hidden = hidden.broadcast_mul(&mask.unsqueeze(2)?.broadcast_as((
            batch,
            sequence,
            self.model_dim,
        ))?)?;
        for block in &self.blocks {
            hidden = block.forward_t(&hidden, mask, train)?;
        }
        let pooled = masked_mean_specialist(&hidden, mask)?;
        let pair_global = self
            .pair_global_projection
            .forward(&masked_mean_specialist(&pair_summary, mask)?)?;
        let features = Tensor::cat(
            &[
                &representation.ccs_embedding,
                &representation.foundation.peptide_embedding,
                &pooled,
                &pair_global,
                &physics,
            ],
            1,
        )?;
        let mut hidden = self.hidden.forward(&features)?;
        if let Some(prior) = &self.length_mass {
            hidden = (hidden + prior.forward(&Self::length_mass_features(mask, context)?)?)?;
        }
        let hidden = hidden.relu()?;
        let hidden = self.bottleneck.forward(&hidden)?.relu()?;
        let ccs = self.output.forward(&hidden)?;
        let proxy = if need_auxiliary {
            self.conformation_proxy
                .as_ref()
                .map(|head| head.forward(&hidden))
                .transpose()?
        } else {
            None
        };
        Ok((ccs, proxy))
    }
}

/// Charge-invariant-RT-only attention bias: every non-context query is blocked from the CCS
/// and MS2 task keys. Used by the ONNX export (which refuses `acquisition_invariant_ccs`).
pub fn context_isolation_bias_values(tokens: usize) -> Vec<f32> {
    isolation_bias_values(tokens, true, false)
}

/// Row-major `[tokens, tokens]` attention bias for the context-isolation flags (shared with
/// ONNX export). `charge_invariant_rt`: queries other than the CCS/MS2 tokens may not attend
/// to the CCS/MS2 keys. `acquisition_invariant_ccs`: queries other than the MS2 token may not
/// attend to the MS2 key, the only token that carries NCE and instrument.
pub(crate) fn isolation_bias_values(
    tokens: usize,
    charge_invariant_rt: bool,
    acquisition_invariant_ccs: bool,
) -> Vec<f32> {
    let mut values = vec![0.0f32; tokens * tokens];
    for query in 0..tokens {
        if charge_invariant_rt && query != TASK_CCS && query != TASK_MS2 {
            values[query * tokens + TASK_CCS] = -10_000.0;
            values[query * tokens + TASK_MS2] = -10_000.0;
        }
        if acquisition_invariant_ccs && query != TASK_MS2 {
            values[query * tokens + TASK_MS2] = -10_000.0;
        }
    }
    values
}

/// `context` with NCE and instrument hidden (zero values, zero presence); charge and m/z kept.
fn acquisition_free_context(context: &PrecursorContextBatch) -> Result<PrecursorContextBatch> {
    let mut free = context.clone();
    free.nce = context.nce.zeros_like()?;
    free.nce_present = context.nce_present.zeros_like()?;
    free.instrument_ids = context.instrument_ids.zeros_like()?;
    free.instrument_present = context.instrument_present.zeros_like()?;
    Ok(free)
}

fn specialist_scalar_context(context: &PrecursorContextBatch) -> Result<Tensor> {
    let scaled_charge = context.charge.affine(1.0 / 6.0, 0.0)?.unsqueeze(1)?;
    let scaled_mz = context
        .precursor_mz
        .affine(1.0 / 2000.0, 0.0)?
        .unsqueeze(1)?;
    let scaled_nce = context.nce.affine(1.0 / 50.0, 0.0)?.unsqueeze(1)?;
    Tensor::cat(
        &[
            &scaled_charge,
            &context.charge_present.unsqueeze(1)?,
            &scaled_mz,
            &context.precursor_mz_present.unsqueeze(1)?,
            &scaled_nce,
            &context.nce_present.unsqueeze(1)?,
        ],
        1,
    )
}

fn masked_mean_specialist(hidden: &Tensor, mask: &Tensor) -> Result<Tensor> {
    let (batch, sequence, dim) = hidden.dims3()?;
    let expanded = mask.unsqueeze(2)?.broadcast_as((batch, sequence, dim))?;
    let numerator = hidden.broadcast_mul(&expanded)?.sum(1)?;
    let denominator = mask.sum(1)?.clamp(1.0, f64::INFINITY)?.unsqueeze(1)?;
    numerator.broadcast_div(&denominator)
}

/// Version-free production peptide-property model using the residue-pair/task-token backbone.
#[derive(Clone)]
pub(crate) struct PairTaskPeptideModel {
    encoder: ProductionPairEncoder,
    rt_head_hidden: Linear,
    rt_head_output: Linear,
    ccs_head_hidden: Linear,
    ccs_head_output: Linear,
    ms2_head_hidden: Linear,
    ms2_head_output: Linear,
    residue_head: Linear,
    chemistry_head: Linear,
    contrastive_head: Linear,
    pair_class_head: Option<Linear>,
    chemistry_summary_head: Option<Linear>,
    rt_specialist: Option<NativeRtSpecialist>,
    ms2_specialist: Option<NativeMs2Specialist>,
    mobility_specialist: Option<PairAwareMobilitySpecialist>,
    specialist_config: SpecialistConfig,
    config: Config,
}

impl PairTaskPeptideModel {
    pub(crate) fn encoder_export_boundary(&self) -> PairEncoderExportBoundary {
        PairEncoderExportBoundary {
            model_dim: self.config.model_dim,
            attention_heads: self.config.num_attention_heads,
            graph_hidden_dim: self.config.graph_hidden_dim,
            pair_dim: self.config.pair_dim(),
            pair_ff_dim: self.config.pair_ff_dim(),
            residue_ff_dim: self.config.transformer_ff_dim,
            sequence_len: self.config.max_sequence_len,
            graph_layers: self.encoder.graph_layers.len(),
            interaction_layers: self.encoder.interaction_blocks.len(),
            checkpoint_prefix: "",
        }
    }

    pub(crate) fn new(
        config: Config,
        specialist_config: SpecialistConfig,
        auxiliary_heads: bool,
        vb: VarBuilder<'_>,
    ) -> Result<Self> {
        config.validate().map_err(candle_core::Error::Msg)?;
        let encoder = ProductionPairEncoder::new(config.clone(), vb.pp("encoder"))?;
        let ccs_context_dim = 2;
        Ok(Self {
            rt_head_hidden: nn::linear(
                config.model_dim,
                config.model_dim,
                vb.pp("heads.rt.hidden"),
            )?,
            rt_head_output: nn::linear(config.model_dim, 1, vb.pp("heads.rt.output"))?,
            ccs_head_hidden: nn::linear(
                config.model_dim + ccs_context_dim,
                config.model_dim,
                vb.pp("heads.ccs.hidden"),
            )?,
            ccs_head_output: nn::linear(config.model_dim, 1, vb.pp("heads.ccs.output"))?,
            ms2_head_hidden: nn::linear(
                3 * config.model_dim,
                config.transformer_ff_dim,
                vb.pp("heads.ms2.hidden"),
            )?,
            ms2_head_output: nn::linear(
                config.transformer_ff_dim,
                config.ms2_fragment_channels,
                vb.pp("heads.ms2.output"),
            )?,
            residue_head: nn::linear(config.model_dim, 21, vb.pp("heads.masked_residue"))?,
            chemistry_head: nn::linear(
                config.model_dim,
                config.atom_feature_dim,
                vb.pp("heads.chemistry"),
            )?,
            contrastive_head: nn::linear(
                config.model_dim,
                config.contrastive_dim,
                vb.pp("heads.contrastive"),
            )?,
            pair_class_head: auxiliary_heads
                .then(|| nn::linear(config.pair_dim(), 6, vb.pp("heads.pair_classes")))
                .transpose()?,
            chemistry_summary_head: auxiliary_heads
                .then(|| nn::linear(config.model_dim, 8, vb.pp("heads.chemistry_summary")))
                .transpose()?,
            rt_specialist: (specialist_config.enabled && specialist_config.rt)
                .then(|| {
                    NativeRtSpecialist::new(
                        config.model_dim,
                        specialist_config.mlp_hidden_dim,
                        specialist_config.mlp_bottleneck_dim,
                        vb.pp("specialists.rt"),
                    )
                })
                .transpose()?,
            ms2_specialist: (specialist_config.enabled && specialist_config.ms2)
                .then(|| {
                    NativeMs2Specialist::new(
                        &config,
                        specialist_config.ms2_residual_blend,
                        specialist_config.ms2_fragment_tokens,
                        specialist_config.ms2_context_layers,
                        specialist_config.ms2_fragment_layers,
                        vb.pp("specialists.ms2"),
                    )
                })
                .transpose()?,
            mobility_specialist: (specialist_config.enabled && specialist_config.mobility_ccs)
                .then(|| {
                    PairAwareMobilitySpecialist::new(
                        &config,
                        auxiliary_heads,
                        specialist_config.mobility_length_mass,
                        &specialist_config,
                        vb.pp("specialists.mobility_ccs"),
                    )
                })
                .transpose()?,
            specialist_config,
            encoder,
            config,
        })
    }

    pub(crate) fn forward_parity_intermediates_t(
        &self,
        batch: &FoundationBatch,
        context: &PrecursorContextBatch,
        train: bool,
    ) -> candle_core::Result<(
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
    )> {
        let chemistry_targets = mean_raw_chemistry(batch)?;
        let (batch_size, sequence_len, atom_count, feature_dim) = batch.atom_features.dims4()?;
        let graph_count = batch_size * sequence_len;
        let atoms = batch
            .atom_features
            .reshape((graph_count, atom_count, feature_dim))?;
        let adjacency = batch
            .adjacency
            .reshape((graph_count, atom_count, atom_count))?;
        let atom_mask = batch.atom_mask.reshape((graph_count, atom_count))?;
        let mut atom_hidden = self.encoder.atom_input.forward(&atoms)?;
        atom_hidden = atom_hidden.broadcast_mul(&atom_mask.unsqueeze(2)?.broadcast_as((
            graph_count,
            atom_count,
            self.config.graph_hidden_dim,
        ))?)?;
        for layer in &self.encoder.graph_layers {
            atom_hidden = layer.forward(&atom_hidden, &adjacency, &atom_mask)?;
        }
        let atom_sum = atom_hidden.sum(1)?;
        let atom_denominator = atom_mask.sum(1)?.clamp(1.0, f64::INFINITY)?.unsqueeze(1)?;
        let graph_residue = self
            .encoder
            .graph_to_residue
            .forward(&atom_sum.broadcast_div(&atom_denominator)?)?
            .reshape((batch_size, sequence_len, self.config.model_dim))?;
        let raw_residue = self
            .encoder
            .chemistry_to_residue
            .forward(&chemistry_targets)?;
        let identity = self.encoder.residue_embedding.forward(&batch.residue_ids)?;
        let positions: Vec<u32> = (0..sequence_len as u32).collect();
        let position_ids = Tensor::from_vec(positions, sequence_len, batch.residue_ids.device())?
            .to_dtype(DType::U32)?;
        let position = self
            .encoder
            .position_embedding
            .forward(&position_ids)?
            .unsqueeze(0)?
            .broadcast_as((batch_size, sequence_len, self.config.model_dim))?;
        let residue_pre_norm =
            (((graph_residue.clone() + &raw_residue)? + &identity)? + &position)?;
        let mut residues = self.encoder.residue_input_norm.forward(&residue_pre_norm)?;
        residues = mask_token_state(&residues, &batch.residue_mask)?;
        let task_tokens = self
            .encoder
            .contextual_task_tokens(batch.atom_features.dims4()?.0, context)?;
        let hidden = Tensor::cat(&[&task_tokens, &residues], 1)?.contiguous()?;
        let task_mask = Tensor::ones((hidden.dims3()?.0, TASK_COUNT), DType::F32, hidden.device())?;
        let token_mask = Tensor::cat(&[&task_mask, &batch.residue_mask], 1)?;
        let pair_mask = token_mask
            .unsqueeze(2)?
            .broadcast_mul(&token_mask.unsqueeze(1)?)?;

        // Keep the native pair-initialization components available for parity diagnostics.
        // These deliberately mirror initialize_pair_state rather than reusing exporter names.
        let (batch_size, tokens, _) = hidden.dims3()?;
        let hidden_contiguous = hidden.contiguous()?;
        let pair_left_rows = self.encoder.pair_left.forward(&hidden_contiguous)?;
        let pair_right_rows = self.encoder.pair_right.forward(&hidden_contiguous)?;
        let chemistry_left_rows = self
            .encoder
            .pair_chemistry_left
            .forward(&chemistry_targets)?;
        let chemistry_right_rows = self
            .encoder
            .pair_chemistry_right
            .forward(&chemistry_targets)?;
        let task_zeros = Tensor::zeros(
            (batch_size, TASK_COUNT, self.config.pair_dim()),
            DType::F32,
            hidden.device(),
        )?;
        let chemistry_left_rows = Tensor::cat(&[&task_zeros, &chemistry_left_rows], 1)?;
        let chemistry_right_rows = Tensor::cat(&[&task_zeros, &chemistry_right_rows], 1)?;
        let relative_features = relative_pair_features(
            self.config.max_sequence_len,
            self.config.max_sequence_len,
            hidden.device(),
        )?;
        let relative_projection = self
            .encoder
            .pair_relative_projection
            .forward(
                &relative_features
                    .reshape((tokens * tokens, RELATIVE_FEATURE_DIM))?
                    .contiguous()?,
            )?
            .reshape((1, tokens, tokens, self.config.pair_dim()))?;
        let mut pair =
            self.encoder
                .initialize_pair_state(&hidden, &chemistry_targets, &pair_mask)?;
        let pair_initial = pair.clone();
        let isolation_bias = self.encoder.context_isolation_bias(tokens, hidden.device())?;
        let mut hidden = hidden;
        let mut hidden_after_interaction_0 = hidden.clone();
        let mut pair_after_interaction_0 = pair.clone();
        let mut hidden_after_interaction_1 = hidden.clone();
        let mut pair_after_interaction_1 = pair.clone();
        let mut attention_0 = hidden.clone();
        let mut hidden_after_attention_0 = hidden.clone();
        let mut pair_after_update_0 = pair.clone();
        let mut pair_after_transition_0 = pair.clone();
        let mut hidden_after_residue_transition_0 = hidden.clone();
        let mut normalized_hidden_0 = hidden.clone();
        let mut normalized_pair_0 = pair.clone();
        for (index, block) in self.encoder.interaction_blocks.iter().enumerate() {
            if index == 0 && !train {
                (
                    normalized_hidden_0,
                    normalized_pair_0,
                    attention_0,
                    hidden_after_attention_0,
                    pair_after_update_0,
                    pair_after_transition_0,
                    hidden_after_residue_transition_0,
                ) = block.forward_parity_t(
                    &hidden,
                    &pair,
                    &token_mask,
                    &pair_mask,
                    isolation_bias.as_ref(),
                )?;
                hidden = hidden_after_residue_transition_0.clone();
                pair = pair_after_transition_0.clone();
            } else {
                (hidden, pair) = block.forward_t(
                    &hidden,
                    &pair,
                    &token_mask,
                    &pair_mask,
                    isolation_bias.as_ref(),
                    train,
                )?;
            }
            match index {
                0 => {
                    hidden_after_interaction_0 = hidden.clone();
                    pair_after_interaction_0 = pair.clone();
                }
                1 => {
                    hidden_after_interaction_1 = hidden.clone();
                    pair_after_interaction_1 = pair.clone();
                }
                _ => {}
            }
        }
        hidden = self.encoder.residue_output_norm.forward(&hidden)?;
        hidden = mask_token_state(&hidden, &token_mask)?;
        Ok((
            chemistry_targets,
            graph_residue,
            raw_residue,
            residue_pre_norm,
            residues,
            task_tokens,
            pair_initial,
            hidden,
            pair,
            pair_left_rows,
            pair_right_rows,
            chemistry_left_rows,
            chemistry_right_rows,
            relative_projection,
            hidden_after_interaction_0,
            pair_after_interaction_0,
            hidden_after_interaction_1,
            pair_after_interaction_1,
            attention_0,
            hidden_after_attention_0,
            pair_after_update_0,
            pair_after_transition_0,
            hidden_after_residue_transition_0,
            normalized_hidden_0,
            normalized_pair_0,
        ))
    }
    pub(crate) fn forward_representation_t(
        &self,
        batch: &FoundationBatch,
        context: &PrecursorContextBatch,
        train: bool,
    ) -> candle_core::Result<(Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)> {
        let representation = self.encoder.forward_t(batch, context, train)?;
        Ok((
            representation.rt_embedding,
            representation.ccs_embedding,
            representation.ms2_embedding,
            representation.foundation.peptide_embedding,
            representation.foundation.residue_embeddings,
            representation.pair_embeddings,
        ))
    }

    pub(crate) fn forward_t(
        &self,
        batch: &FoundationBatch,
        context: &PrecursorContextBatch,
        train: bool,
    ) -> Result<MultiTaskOutput> {
        self.forward_impl(batch, context, train, false)
            .map(|(main, _)| main)
    }
    pub(crate) fn forward_with_auxiliaries_t(
        &self,
        batch: &FoundationBatch,
        context: &PrecursorContextBatch,
        train: bool,
    ) -> Result<(MultiTaskOutput, Option<PairTaskAuxiliaryPredictions>)> {
        self.forward_impl(batch, context, train, true)
    }

    fn forward_impl(
        &self,
        batch: &FoundationBatch,
        context: &PrecursorContextBatch,
        train: bool,
        need_auxiliary: bool,
    ) -> Result<(MultiTaskOutput, Option<PairTaskAuxiliaryPredictions>)> {
        let representation = self.encoder.forward_t(batch, context, train)?;
        // Acquisition-invariant CCS: the RT and CCS paths read a context with NCE and instrument
        // hidden (the trunk is already isolated by the attention mask); MS2 keeps `context`.
        let acquisition_free = self
            .config
            .acquisition_invariant_ccs
            .then(|| acquisition_free_context(context))
            .transpose()?;
        let property_context = acquisition_free.as_ref().unwrap_or(context);
        let rt = if let Some(specialist) = &self.rt_specialist {
            specialist.forward(
                &representation,
                property_context,
                self.config.charge_invariant_rt,
            )?
        } else {
            self.rt_head_output.forward(
                &self
                    .rt_head_hidden
                    .forward(&representation.rt_embedding)?
                    .relu()?,
            )?
        };

        let scaled_charge = context.charge.affine(1.0 / 6.0, 0.0)?.unsqueeze(1)?;
        let ccs_scalar_context = match self.config.ccs_context_mode {
            CcsContextMode::ChargePresence => {
                Tensor::cat(&[&scaled_charge, &context.charge_present.unsqueeze(1)?], 1)?
            }
            CcsContextMode::NeutralMassCharge => {
                let neutral_mass = context.precursor_mz.broadcast_mul(&context.charge)?;
                let physical_present = context
                    .precursor_mz_present
                    .broadcast_mul(&context.charge_present)?;
                let scaled_neutral_mass = neutral_mass
                    .broadcast_mul(&physical_present)?
                    .affine(1.0 / 3000.0, 0.0)?
                    .unsqueeze(1)?;
                Tensor::cat(&[&scaled_neutral_mass, &scaled_charge], 1)?
            }
        };
        let ccs_features = Tensor::cat(&[&representation.ccs_embedding, &ccs_scalar_context], 1)?;
        let ccs_residual = self
            .ccs_head_output
            .forward(&self.ccs_head_hidden.forward(&ccs_features)?.relu()?)?;
        let legacy_ccs = if let Some(physics_baseline) = &self.config.ccs_physics_baseline {
            let baseline = standardized_ccs_physics_baseline(
                &representation.foundation,
                property_context,
                physics_baseline,
            )?;
            (&baseline + &ccs_residual)?
        } else {
            ccs_residual
        };
        let (ccs, conformation_proxy) = if let Some(specialist) = &self.mobility_specialist {
            specialist.forward_with_proxy_t(
                &representation,
                property_context,
                train,
                need_auxiliary,
            )?
        } else {
            (legacy_ccs, None)
        };

        let ms2 = if let Some(specialist) = &self.ms2_specialist {
            let base_ms2 = if self.specialist_config.ms2_residual_blend {
                Some(self.forward_ms2(&representation, batch)?)
            } else {
                None
            };
            specialist.forward_t(
                &representation,
                batch,
                context,
                self.config.ms2_output_activation,
                base_ms2.as_ref(),
                train,
            )?
        } else {
            self.forward_ms2(&representation, batch)?
        };
        let residue_logits = self
            .residue_head
            .forward(&representation.foundation.residue_embeddings)?;
        let chemistry_reconstruction = self
            .chemistry_head
            .forward(&representation.foundation.residue_embeddings)?;
        let contrastive_projection = self
            .contrastive_head
            .forward(&representation.foundation.peptide_embedding)?;

        // Construct auxiliary tensors before moving the shared representation
        // into the public prediction struct. Old checkpoints have no such heads.
        let auxiliaries = if need_auxiliary {
            if let (Some(pair_head), Some(chemistry_head)) =
                (&self.pair_class_head, &self.chemistry_summary_head)
            {
                let (batch_size, seq_len, _) =
                    representation.foundation.residue_embeddings.dims3()?;
                let pair = representation
                    .pair_embeddings
                    .narrow(1, TASK_COUNT, seq_len)?
                    .narrow(2, TASK_COUNT, seq_len)?
                    .contiguous()?;
                let pair_logits = pair_head
                    .forward(
                        &pair.reshape((batch_size * seq_len * seq_len, self.config.pair_dim()))?,
                    )?
                    .reshape((batch_size, seq_len, seq_len, 6))?;
                let chemistry_summary =
                    chemistry_head.forward(&representation.foundation.peptide_embedding)?;
                Some(PairTaskAuxiliaryPredictions {
                    pair_logits,
                    chemistry_summary,
                    conformation_proxy,
                })
            } else {
                None
            }
        } else {
            None
        };
        Ok((
            MultiTaskOutput {
                foundation: representation.foundation,
                rt,
                ccs,
                ms2,
                residue_logits,
                chemistry_reconstruction,
                contrastive_projection,
            },
            auxiliaries,
        ))
    }

    fn forward_ms2(
        &self,
        representation: &PairRepresentation,
        batch: &FoundationBatch,
    ) -> Result<Tensor> {
        let (batch_size, sequence_len, model_dim) =
            representation.foundation.residue_embeddings.dims3()?;
        if sequence_len < 2 {
            candle_core::bail!(
                "foundation pair MS2 forward requires at least two sequence positions"
            );
        }
        let cleavages = sequence_len - 1;
        let left = representation
            .foundation
            .residue_embeddings
            .narrow(1, 0, cleavages)?;
        let right = representation
            .foundation
            .residue_embeddings
            .narrow(1, 1, cleavages)?;
        let task = representation
            .ms2_embedding
            .unsqueeze(1)?
            .broadcast_as((batch_size, cleavages, model_dim))?;
        let features = Tensor::cat(&[&left, &right, &task], 2)?.contiguous()?;
        let hidden = self
            .ms2_head_hidden
            .forward(
                &features
                    .reshape((batch_size * cleavages, 3 * model_dim))?
                    .contiguous()?,
            )?
            .relu()?;
        let logits = self.ms2_head_output.forward(&hidden)?.reshape((
            batch_size,
            cleavages,
            self.config.ms2_fragment_channels,
        ))?;
        let prediction = apply_ms2_output_activation(&logits, self.config.ms2_output_activation)?;
        let cleavage_mask = batch
            .residue_mask
            .narrow(1, 0, cleavages)?
            .broadcast_mul(&batch.residue_mask.narrow(1, 1, cleavages)?)?
            .unsqueeze(2)?
            .broadcast_as((batch_size, cleavages, self.config.ms2_fragment_channels))?;
        prediction.broadcast_mul(&cleavage_mask)
    }
}

fn mean_raw_chemistry(batch: &FoundationBatch) -> Result<Tensor> {
    let raw_sum = batch.atom_features.sum(2)?;
    let denominator = batch
        .atom_mask
        .sum(2)?
        .clamp(1.0, f64::INFINITY)?
        .unsqueeze(2)?;
    raw_sum.broadcast_div(&denominator)
}

fn mask_token_state(hidden: &Tensor, token_mask: &Tensor) -> Result<Tensor> {
    let (batch, tokens, dim) = hidden.dims3()?;
    hidden.broadcast_mul(
        &token_mask
            .unsqueeze(2)?
            .broadcast_as((batch, tokens, dim))?,
    )
}

fn mask_pair_state(pair: &Tensor, pair_mask: &Tensor) -> Result<Tensor> {
    let (batch, left, right, dim) = pair.dims4()?;
    pair.broadcast_mul(
        &pair_mask
            .unsqueeze(3)?
            .broadcast_as((batch, left, right, dim))?,
    )
}

fn relative_pair_features(
    sequence_len: usize,
    norm_len: usize,
    device: &candle_core::Device,
) -> Result<Tensor> {
    let tokens = TASK_COUNT + sequence_len;
    let denom = norm_len.max(1) as f32;
    let mut values = Vec::with_capacity(tokens * tokens * RELATIVE_FEATURE_DIM);
    for i in 0..tokens {
        for j in 0..tokens {
            let i_residue = i >= TASK_COUNT;
            let j_residue = j >= TASK_COUNT;
            let i_pos = if i_residue {
                (i - TASK_COUNT) as f32
            } else {
                0.0
            };
            let j_pos = if j_residue {
                (j - TASK_COUNT) as f32
            } else {
                0.0
            };
            let signed = if i_residue && j_residue {
                (j_pos - i_pos) / denom
            } else {
                0.0
            };
            values.extend_from_slice(&[
                signed,
                signed.abs(),
                i_pos / denom,
                j_pos / denom,
                if i == j { 1.0 } else { 0.0 },
                if i_residue && j_residue { 1.0 } else { 0.0 },
            ]);
        }
    }
    Tensor::from_vec(values, (1, tokens, tokens, RELATIVE_FEATURE_DIM), device)
}

#[cfg(test)]
mod tests {
    use super::super::featurize::{Modification, PeptideGraphFeaturizer, Peptidoform};
    use super::*;
    use candle_core::Device;
    use candle_nn::{VarBuilder, VarMap};

    fn smoke_config() -> Config {
        let mut config = Config::default();
        config.max_sequence_len = 12;
        config.graph_hidden_dim = 32;
        config.graph_layers = 1;
        config.model_dim = 64;
        config.num_attention_heads = 4;
        config.transformer_ff_dim = 128;
        config.transformer_layers = 1;
        config.dropout = 0.0;
        config.contrastive_dim = 32;
        config
    }

    #[test]
    fn relative_pair_features_cover_tasks_and_residues() {
        let features = relative_pair_features(8, 8, &Device::Cpu).unwrap();
        assert_eq!(
            features.dims4().unwrap(),
            (1, TASK_COUNT + 8, TASK_COUNT + 8, RELATIVE_FEATURE_DIM)
        );
    }

    #[test]
    fn native_residue_embedding_position_embedding_and_input_norm_shapes() -> Result<()> {
        let device = Device::Cpu;
        let config = smoke_config();
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &device);
        let _encoder = ProductionPairEncoder::new(config.clone(), vb)?;
        let vars = varmap.data().lock().unwrap();

        assert_eq!(
            vars.get("sequence.residue_embedding.weight")
                .expect("residue embedding")
                .dims(),
            &[21, config.model_dim]
        );
        assert_eq!(
            vars.get("sequence.position_embedding.weight")
                .expect("position embedding")
                .dims(),
            &[config.max_sequence_len, config.model_dim]
        );
        assert_eq!(
            vars.get("sequence.input_norm.weight")
                .expect("input norm weight")
                .dims(),
            &[config.model_dim]
        );
        assert_eq!(
            vars.get("sequence.input_norm.bias")
                .expect("input norm bias")
                .dims(),
            &[config.model_dim]
        );
        Ok(())
    }

    #[test]
    fn ms2_residual_gate_preserves_pair_head_at_step_zero_and_has_gradients() -> Result<()> {
        let device = Device::Cpu;
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &device);
        let gate = zero_initialized_ms2_blend_gate(3, 2, vb.pp("gate"))?;
        let base = Tensor::new(&[[[0.2f32, 0.7], [0.4, 0.1]]], &device)?;
        let native = Tensor::new(&[[[0.9f32, 0.2], [0.8, 0.6]]], &device)?;
        let tokens = Tensor::new(&[[[1.0f32, 2.0, 3.0], [0.5, 1.5, 4.0]]], &device)?;
        let output = blend_native_ms2_with_base(&base, &native, &tokens, &gate)?;
        let max_difference = (&output - &base)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(
            max_difference <= 1.0e-7,
            "blend must preserve base MS2 at initialization"
        );

        let gradients = output.sum_all()?.backward()?;
        let vars = varmap.data().lock().unwrap();
        let weight = vars.get("gate.weight").expect("gate variable");
        let gradient = gradients.get(weight).expect("gate receives gradient");
        assert!(gradient.sqr()?.sum_all()?.to_scalar::<f32>()? > 0.0);
        Ok(())
    }

    #[test]
    fn blended_specialist_matches_pair_ms2_head_at_initialization() -> Result<()> {
        let device = Device::Cpu;
        let mut config = smoke_config();
        config.ms2_output_activation = super::super::config::Ms2OutputActivation::Softplus;
        let featurizer = PeptideGraphFeaturizer::new(config.clone())?;
        let batch = featurizer.featurize(&[Peptidoform::unmodified("PEPTIDE")], &device)?;
        let context = PrecursorContextBatch::unknown(1, &device)?;
        // Share VarMap/variable names so the established head and encoder have
        // identical parameters across both model configurations.
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &device);
        let blended = PairTaskPeptideModel::new(
            config.clone(),
            SpecialistConfig::default(),
            false,
            vb.clone(),
        )?;
        let baseline = PairTaskPeptideModel::new(
            config,
            SpecialistConfig {
                ms2: false,
                ..SpecialistConfig::default()
            },
            false,
            vb,
        )?;
        let new_output = blended.forward_t(&batch, &context, false)?;
        let base_output = baseline.forward_t(&batch, &context, false)?;
        let difference = (&new_output.ms2 - &base_output.ms2)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(
            difference <= 1.0e-6,
            "blended MS2 must start at the working pair head"
        );
        Ok(())
    }

    #[test]
    fn ms2_layer_ablations_support_joint_forward_and_backward() -> Result<()> {
        let device = Device::Cpu;
        let config = smoke_config();
        let batch = PeptideGraphFeaturizer::new(config.clone())?.featurize(
            &[
                Peptidoform::unmodified("PEPTIDEK"),
                Peptidoform::unmodified("ACDK"),
            ],
            &device,
        )?;
        let context = PrecursorContextBatch::unknown(2, &device)?;
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &device);
        // Disable the initially-zero residual gate so this test exercises the
        // specialist itself, rather than passing by returning the base MS2 head.
        let specialists = SpecialistConfig {
            ms2_residual_blend: false,
            ms2_context_layers: 1,
            ms2_fragment_layers: 1,
            ..SpecialistConfig::default()
        };
        let baseline =
            PairTaskPeptideModel::new(config.clone(), specialists.clone(), false, vb.clone())?
                .forward_t(&batch, &context, false)?;
        for (context_layers, fragment_layers) in [(0, 1), (1, 0), (0, 0)] {
            let model = PairTaskPeptideModel::new(
                config.clone(),
                SpecialistConfig {
                    ms2_context_layers: context_layers,
                    ms2_fragment_layers: fragment_layers,
                    ..specialists.clone()
                },
                false,
                vb.clone(),
            )?;
            let output = model.forward_t(&batch, &context, false)?;
            assert_eq!(output.ms2.dims(), baseline.ms2.dims());
            for (actual, expected) in [(&output.rt, &baseline.rt), (&output.ccs, &baseline.ccs)] {
                assert!((actual - expected)?.abs()?.max_all()?.to_scalar::<f32>()? < 1e-6);
            }
            let intensities = output.ms2.to_vec3::<f32>()?;
            assert!(intensities
                .iter()
                .flatten()
                .flatten()
                .all(|x| x.is_finite() && *x >= 0.0));
            // The second peptide has four residues, so only three cleavages
            // may be nonzero even when neither transformer applies its mask.
            assert!(intensities[1][3..].iter().flatten().all(|x| *x == 0.0));
            let gradients = output.ms2.sum_all()?.backward()?;
            let variables = varmap.data().lock().unwrap();
            let projection = variables
                .get("specialists.ms2.fragment_projection.weight")
                .expect("fragment projection remains in every ablation");
            let gradient = gradients
                .get(projection)
                .expect("MS2 projection receives gradients");
            assert!(gradient.sqr()?.sum_all()?.to_scalar::<f32>()? > 0.0);
        }
        Ok(())
    }

    #[test]
    fn fragment_token_specialist_matches_pair_ms2_head_at_initialization() -> Result<()> {
        let device = Device::Cpu;
        let mut config = smoke_config();
        config.ms2_output_activation = super::super::config::Ms2OutputActivation::Softplus;
        let featurizer = PeptideGraphFeaturizer::new(config.clone())?;
        let batch = featurizer.featurize(
            &[
                Peptidoform::unmodified("PEPTIDEK"),
                Peptidoform::unmodified("ACDK"),
            ],
            &device,
        )?;
        let context = PrecursorContextBatch::unknown(2, &device)?;
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &device);
        let tokens = PairTaskPeptideModel::new(
            config.clone(),
            SpecialistConfig {
                ms2_fragment_tokens: true,
                ..SpecialistConfig::default()
            },
            false,
            vb.clone(),
        )?;
        let baseline = PairTaskPeptideModel::new(
            config,
            SpecialistConfig {
                ms2: false,
                ..SpecialistConfig::default()
            },
            false,
            vb,
        )?;
        let out = tokens.forward_t(&batch, &context, false)?;
        let base = baseline.forward_t(&batch, &context, false)?;
        assert_eq!(out.ms2.dims(), base.ms2.dims(), "same fragment canvas");
        let difference = (&out.ms2 - &base.ms2)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(
            difference <= 1.0e-6,
            "fragment tokens must start at the pair head"
        );

        // The new parameters exist and receive gradient through the per-fragment gate.
        let gradients = out.ms2.sum_all()?.backward()?;
        let vars = varmap.data().lock().unwrap();
        for name in [
            "specialists.ms2.fragment_tokens.blend_gate.weight",
            "specialists.ms2.fragment_tokens.channel_embedding.weight",
        ] {
            assert!(vars.contains_key(name), "missing {name}");
        }
        let gate = vars
            .get("specialists.ms2.fragment_tokens.blend_gate.weight")
            .unwrap();
        let g = gradients.get(gate).expect("gate gradient");
        assert!(g.sqr()?.sum_all()?.to_scalar::<f32>()? > 0.0);
        // Default path is unchanged: the old 8-channel gate is NOT created with tokens on.
        assert!(!vars.contains_key("specialists.ms2.blend_gate.weight"));
        Ok(())
    }

    #[test]
    fn mobility_length_mass_prior_starts_exact_and_learns() -> Result<()> {
        let device = Device::Cpu;
        let config = smoke_config();
        let featurizer = PeptideGraphFeaturizer::new(config.clone())?;
        let batch = featurizer.featurize(
            &[
                Peptidoform::unmodified("PEPTIDEK"),
                Peptidoform::unmodified("ACDKLMNPQR"),
            ],
            &device,
        )?;
        let mut context = PrecursorContextBatch::unknown(2, &device)?;
        context.charge = Tensor::new(&[2.0f32, 3.0], &device)?;
        context.charge_present = Tensor::new(&[1.0f32, 1.0], &device)?;
        context.precursor_mz = Tensor::new(&[450.0f32, 400.0], &device)?;
        context.precursor_mz_present = Tensor::new(&[1.0f32, 1.0], &device)?;
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &device);
        let prior = PairTaskPeptideModel::new(
            config.clone(),
            SpecialistConfig {
                mobility_length_mass: true,
                ..SpecialistConfig::default()
            },
            false,
            vb.clone(),
        )?;
        let base = PairTaskPeptideModel::new(config, SpecialistConfig::default(), false, vb)?;
        let out = prior.forward_t(&batch, &context, false)?;
        let reference = base.forward_t(&batch, &context, false)?;
        let difference = (&out.ccs - &reference.ccs)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(
            difference <= 1.0e-6,
            "length/mass prior must start exactly at the old CCS"
        );
        let gradients = out.ccs.sum_all()?.backward()?;
        let vars = varmap.data().lock().unwrap();
        let weight = vars
            .get("specialists.mobility_ccs.length_mass.weight")
            .expect("prior weight exists when enabled");
        let g = gradients.get(weight).expect("prior gradient");
        assert!(
            g.sqr()?.sum_all()?.to_scalar::<f32>()? > 0.0,
            "prior must receive gradient"
        );
        Ok(())
    }

    #[test]
    fn default_specialist_config_keeps_length_mass_prior_off() -> Result<()> {
        assert!(!SpecialistConfig::default().mobility_length_mass);
        let old: SpecialistConfig = serde_yaml::from_str(
            "{enabled: true, rt: true, ms2: true, mobility_ccs: true, ms2_residual_blend: true}",
        )
        .unwrap();
        assert!(!old.mobility_length_mass);
        let device = Device::Cpu;
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &device);
        PairTaskPeptideModel::new(smoke_config(), SpecialistConfig::default(), false, vb)?;
        let vars = varmap.data().lock().unwrap();
        assert!(
            !vars.keys().any(|k| k.contains("length_mass")),
            "default creates no new variables"
        );
        Ok(())
    }

    #[test]
    fn default_specialist_config_keeps_fragment_tokens_off() {
        assert!(!SpecialistConfig::default().ms2_fragment_tokens);
        let old: SpecialistConfig = serde_yaml::from_str(
            "{enabled: true, rt: true, ms2: true, mobility_ccs: true, ms2_residual_blend: true}",
        )
        .unwrap();
        assert!(
            !old.ms2_fragment_tokens,
            "older configs must deserialize with tokens off"
        );
    }

    #[test]
    fn ms2_residual_gate_rejects_mismatched_fragment_canvases() -> Result<()> {
        let device = Device::Cpu;
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &device);
        let gate = zero_initialized_ms2_blend_gate(3, 2, vb.pp("gate"))?;
        let base = Tensor::zeros((1, 2, 2), DType::F32, &device)?;
        let wrong = Tensor::zeros((1, 2, 3), DType::F32, &device)?;
        let tokens = Tensor::zeros((1, 2, 3), DType::F32, &device)?;
        assert!(blend_native_ms2_with_base(&base, &wrong, &tokens, &gate).is_err());
        Ok(())
    }

    /// Max |RT| and |CCS| change between an absent context and a full charge-3 context.
    fn context_sensitivity(
        charge_invariant_rt: bool,
        specialists: SpecialistConfig,
    ) -> Result<(f32, f32)> {
        let device = Device::Cpu;
        let mut config = smoke_config();
        config.charge_invariant_rt = charge_invariant_rt;
        let featurizer = PeptideGraphFeaturizer::new(config.clone())?;
        let peptides = [
            Peptidoform::unmodified("PEPTIDEK"),
            Peptidoform::unmodified("ACDKLMNPQR"),
        ];
        let batch = featurizer.featurize(&peptides, &device)?;
        let absent = PrecursorContextBatch::unknown(2, &device)?;
        let mut known = PrecursorContextBatch::unknown(2, &device)?;
        known.charge = Tensor::new(&[3.0f32, 3.0], &device)?;
        known.charge_present = Tensor::new(&[1.0f32, 1.0], &device)?;
        known.precursor_mz = Tensor::new(&[310.0f32, 390.0], &device)?;
        known.precursor_mz_present = Tensor::new(&[1.0f32, 1.0], &device)?;
        known.nce = Tensor::new(&[28.0f32, 30.0], &device)?;
        known.nce_present = Tensor::new(&[1.0f32, 1.0], &device)?;
        known.instrument_ids = Tensor::new(&[3u32, 5], &device)?;
        known.instrument_present = Tensor::new(&[1.0f32, 1.0], &device)?;
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &device);
        let model = PairTaskPeptideModel::new(config, specialists, false, vb)?;
        let without = model.forward_t(&batch, &absent, false)?;
        let with = model.forward_t(&batch, &known, false)?;
        let max_abs = |a: &Tensor, b: &Tensor| -> Result<f32> {
            (a - b)?.abs()?.max_all()?.to_scalar::<f32>()
        };
        Ok((
            max_abs(&without.rt, &with.rt)?,
            max_abs(&without.ccs, &with.ccs)?,
        ))
    }

    #[test]
    fn charge_invariant_rt_ignores_precursor_context_but_ccs_does_not() -> Result<()> {
        for specialists in [
            SpecialistConfig::default(),
            SpecialistConfig {
                enabled: false,
                ..SpecialistConfig::default()
            },
        ] {
            let (rt, ccs) = context_sensitivity(true, specialists.clone())?;
            assert!(rt <= 1.0e-6, "charge-invariant RT moved by {rt}");
            assert!(
                ccs > 1.0e-5,
                "CCS must still see precursor context, moved {ccs}"
            );
            let (leaky_rt, _) = context_sensitivity(false, specialists)?;
            assert!(
                leaky_rt > 1.0e-5,
                "default model is expected to leak context into RT (moved {leaky_rt})"
            );
        }
        Ok(())
    }

    /// Max |RT|, |CCS| and |MS2| change when only NCE and instrument change (charge and m/z fixed).
    fn acquisition_sensitivity(
        acquisition_invariant_ccs: bool,
        specialists: SpecialistConfig,
    ) -> Result<(f32, f32, f32)> {
        let device = Device::Cpu;
        let mut config = smoke_config();
        config.acquisition_invariant_ccs = acquisition_invariant_ccs;
        let featurizer = PeptideGraphFeaturizer::new(config.clone())?;
        let peptides = [
            Peptidoform::unmodified("PEPTIDEK"),
            Peptidoform::unmodified("ACDKLMNPQR"),
        ];
        let batch = featurizer.featurize(&peptides, &device)?;
        let mut blind = PrecursorContextBatch::unknown(2, &device)?;
        blind.charge = Tensor::new(&[2.0f32, 3.0], &device)?;
        blind.charge_present = Tensor::new(&[1.0f32, 1.0], &device)?;
        blind.precursor_mz = Tensor::new(&[465.0f32, 390.0], &device)?;
        blind.precursor_mz_present = Tensor::new(&[1.0f32, 1.0], &device)?;
        let mut known = blind.clone();
        known.nce = Tensor::new(&[28.0f32, 30.0], &device)?;
        known.nce_present = Tensor::new(&[1.0f32, 1.0], &device)?;
        known.instrument_ids = Tensor::new(&[3u32, 5], &device)?;
        known.instrument_present = Tensor::new(&[1.0f32, 1.0], &device)?;
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &device);
        let model = PairTaskPeptideModel::new(config, specialists, false, vb)?;
        let without = model.forward_t(&batch, &blind, false)?;
        let with = model.forward_t(&batch, &known, false)?;
        let max_abs = |a: &Tensor, b: &Tensor| -> Result<f32> {
            (a - b)?.abs()?.max_all()?.to_scalar::<f32>()
        };
        Ok((
            max_abs(&without.rt, &with.rt)?,
            max_abs(&without.ccs, &with.ccs)?,
            max_abs(&without.ms2, &with.ms2)?,
        ))
    }

    #[test]
    fn acquisition_invariant_ccs_ignores_nce_and_instrument_but_ms2_does_not() -> Result<()> {
        for specialists in [
            SpecialistConfig::default(),
            SpecialistConfig {
                enabled: false,
                ..SpecialistConfig::default()
            },
        ] {
            let (rt, ccs, ms2) = acquisition_sensitivity(true, specialists.clone())?;
            assert!(rt <= 1.0e-6, "RT moved by {rt}");
            assert!(ccs <= 1.0e-6, "acquisition-invariant CCS moved by {ccs}");
            assert!(
                ms2 > 1.0e-5,
                "MS2 must still see NCE/instrument, moved {ms2}"
            );
            let (_, leaky_ccs, _) = acquisition_sensitivity(false, specialists)?;
            assert!(
                leaky_ccs > 1.0e-5,
                "default model is expected to leak acquisition context into CCS (moved {leaky_ccs})"
            );
        }
        let tokens = TASK_COUNT + 3;
        let values = isolation_bias_values(tokens, false, true);
        for query in 0..tokens {
            for key in 0..tokens {
                let blocked = key == TASK_MS2 && query != TASK_MS2;
                let expected = if blocked { -10_000.0 } else { 0.0 };
                assert_eq!(values[query * tokens + key], expected, "q={query} k={key}");
            }
        }
        // Both flags: the union of the two masks.
        let both = isolation_bias_values(tokens, true, true);
        let rt_only = isolation_bias_values(tokens, true, false);
        for (index, value) in both.iter().enumerate() {
            assert_eq!(*value, rt_only[index].min(values[index]), "index {index}");
        }
        Ok(())
    }

    #[test]
    fn context_free_ccs_trunk_makes_ccs_token_context_free_but_head_keeps_charge() -> Result<()> {
        let device = Device::Cpu;
        let specialists = SpecialistConfig {
            enabled: false,
            ..SpecialistConfig::default()
        };
        let peptides = [
            Peptidoform::unmodified("PEPTIDEK"),
            Peptidoform::unmodified("ACDKLMNPQR"),
        ];
        let mut ctx_a = PrecursorContextBatch::unknown(2, &device)?;
        ctx_a.charge = Tensor::new(&[2.0f32, 2.0], &device)?;
        ctx_a.charge_present = Tensor::new(&[1.0f32, 1.0], &device)?;
        ctx_a.precursor_mz = Tensor::new(&[465.0f32, 390.0], &device)?;
        ctx_a.precursor_mz_present = Tensor::new(&[1.0f32, 1.0], &device)?;
        let mut ctx_b = ctx_a.clone();
        ctx_b.charge = Tensor::new(&[3.0f32, 4.0], &device)?;
        ctx_b.precursor_mz = Tensor::new(&[310.0f32, 260.0], &device)?;
        let max_abs = |a: &Tensor, b: &Tensor| -> Result<f32> {
            (a - b)?.abs()?.max_all()?.to_scalar::<f32>()
        };
        // With the flag the CCS task token fed into the shared trunk carries no acquisition
        // context (cacheable geometry), yet the CCS head must still move with charge because it
        // re-injects `ccs_scalar_context`. Without the flag the token carries charge directly.
        for flag in [false, true] {
            let mut config = smoke_config();
            config.context_free_ccs_trunk = flag;
            let featurizer = PeptideGraphFeaturizer::new(config.clone())?;
            let batch = featurizer.featurize(&peptides, &device)?;
            let varmap = VarMap::new();
            let vb = VarBuilder::from_varmap(&varmap, DType::F32, &device);
            let model = PairTaskPeptideModel::new(config, specialists.clone(), false, vb)?;
            let tok_a = model
                .encoder
                .contextual_task_tokens(2, &ctx_a)?
                .narrow(1, TASK_CCS, 1)?;
            let tok_b = model
                .encoder
                .contextual_task_tokens(2, &ctx_b)?
                .narrow(1, TASK_CCS, 1)?;
            let tok_delta = max_abs(&tok_a, &tok_b)?;
            let out_a = model.forward_t(&batch, &ctx_a, false)?;
            let out_b = model.forward_t(&batch, &ctx_b, false)?;
            let ccs_delta = max_abs(&out_a.ccs, &out_b.ccs)?;
            if flag {
                assert!(
                    tok_delta <= 1.0e-6,
                    "context-free CCS token still moved with charge ({tok_delta})"
                );
                assert!(
                    ccs_delta > 1.0e-5,
                    "CCS head must still re-inject charge ({ccs_delta})"
                );
            } else {
                assert!(
                    tok_delta > 1.0e-5,
                    "default CCS token should carry charge ({tok_delta})"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn context_isolation_bias_blocks_only_context_keys() {
        let tokens = TASK_COUNT + 3;
        let values = context_isolation_bias_values(tokens);
        for query in 0..tokens {
            for key in 0..tokens {
                let blocked =
                    (key == TASK_CCS || key == TASK_MS2) && query != TASK_CCS && query != TASK_MS2;
                let expected = if blocked { -10_000.0 } else { 0.0 };
                assert_eq!(values[query * tokens + key], expected, "q={query} k={key}");
            }
        }
    }

    #[test]
    fn charge_invariant_rt_is_parameter_compatible_and_defaults_off() {
        let base = smoke_config();
        assert!(!base.charge_invariant_rt);
        let mut invariant = base.clone();
        invariant.charge_invariant_rt = true;
        assert!(base.parameter_compatible_with(&invariant));
        let legacy: Config = serde_yaml::from_str("{}").unwrap();
        assert!(!legacy.charge_invariant_rt);
        // Legacy configs serialize exactly as before: the field is omitted while false.
        let serialized = serde_yaml::to_string(&base).unwrap();
        assert!(!serialized.contains("charge_invariant_rt"), "{serialized}");
        let serialized = serde_yaml::to_string(&invariant).unwrap();
        assert!(serialized.contains("charge_invariant_rt: true"));
        let round_trip: Config = serde_yaml::from_str(&serialized).unwrap();
        assert_eq!(round_trip, invariant);
    }

    /// Overwrite every variable with name-seeded integer-LCG values in `[-0.08, 0.08]`.
    ///
    /// Random VarMap initialization is not reproducible across runs; these weights are, so
    /// forward outputs can be pinned as a golden regression baseline.
    fn fill_deterministic(varmap: &VarMap) -> Result<()> {
        let data = varmap.data().lock().unwrap();
        let mut names = data.keys().cloned().collect::<Vec<_>>();
        names.sort();
        for name in names {
            let var = &data[&name];
            let mut state = name.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
                (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
            });
            let values = (0..var.elem_count())
                .map(|_| {
                    state = state
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1_442_695_040_888_963_407);
                    ((state >> 33) % 2001) as f32 / 1000.0 * 0.08 - 0.08
                })
                .collect::<Vec<_>>();
            var.set(&Tensor::from_vec(values, var.shape(), var.device())?)?;
        }
        Ok(())
    }

    fn deterministic_pair_model(
        charge_invariant_rt: bool,
        specialists: SpecialistConfig,
    ) -> Result<(PairTaskPeptideModel, VarMap)> {
        let mut config = smoke_config();
        config.charge_invariant_rt = charge_invariant_rt;
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &Device::Cpu);
        let model = PairTaskPeptideModel::new(config, specialists, false, vb)?;
        fill_deterministic(&varmap)?;
        Ok((model, varmap))
    }

    /// Two peptides under one fully specified precursor context.
    fn known_context(
        charge: f32,
        mz: [f32; 2],
        nce: f32,
        instrument: u32,
    ) -> Result<PrecursorContextBatch> {
        let device = Device::Cpu;
        let mut context = PrecursorContextBatch::unknown(2, &device)?;
        context.charge = Tensor::new(&[charge, charge], &device)?;
        context.charge_present = Tensor::new(&[1.0f32, 1.0], &device)?;
        context.precursor_mz = Tensor::new(&mz, &device)?;
        context.precursor_mz_present = Tensor::new(&[1.0f32, 1.0], &device)?;
        context.nce = Tensor::new(&[nce, nce], &device)?;
        context.nce_present = Tensor::new(&[1.0f32, 1.0], &device)?;
        context.instrument_ids = Tensor::new(&[instrument, instrument], &device)?;
        context.instrument_present = Tensor::new(&[1.0f32, 1.0], &device)?;
        Ok(context)
    }

    fn invariance_contexts() -> Result<Vec<PrecursorContextBatch>> {
        Ok(vec![
            PrecursorContextBatch::unknown(2, &Device::Cpu)?,
            known_context(2.0, [465.2, 590.3], 28.0, 3)?,
            known_context(3.0, [310.5, 393.9], 35.0, 5)?,
            known_context(4.0, [233.1, 295.7], 20.0, 1)?,
        ])
    }

    fn context_test_batch(config: &Config) -> Result<FoundationBatch> {
        let featurizer = PeptideGraphFeaturizer::new(config.clone())?;
        let mut modified = Peptidoform::unmodified("PEPTMIDEK");
        modified
            .modifications
            .push(Modification::mass_delta(4, 15.9949));
        featurizer.featurize(
            &[modified, Peptidoform::unmodified("ACDKLMNPQR")],
            &Device::Cpu,
        )
    }

    fn bits(tensor: &Tensor) -> Result<Vec<u32>> {
        Ok(tensor
            .flatten_all()?
            .to_vec1::<f32>()?
            .into_iter()
            .map(f32::to_bits)
            .collect())
    }

    #[test]
    fn charge_invariant_rt_is_bit_identical_across_precursor_contexts() -> Result<()> {
        for specialists in [
            SpecialistConfig::default(),
            SpecialistConfig {
                enabled: false,
                ..SpecialistConfig::default()
            },
        ] {
            let (model, _varmap) = deterministic_pair_model(true, specialists)?;
            let batch = context_test_batch(&model.config)?;
            let mut reference: Option<(Vec<Vec<u32>>, Tensor, Tensor)> = None;
            for context in invariance_contexts()? {
                let (rt_embedding, _, _, peptide_embedding, residue_embeddings, pair) =
                    model.forward_representation_t(&batch, &context, false)?;
                let output = model.forward_t(&batch, &context, false)?;
                // The context-free stream: RT token, global token, residues, and the pair block
                // over those positions. Only rows/columns of the CCS/MS2 tokens may differ.
                let residue_pair = pair
                    .narrow(1, TASK_COUNT, model.config.max_sequence_len)?
                    .narrow(2, TASK_COUNT, model.config.max_sequence_len)?
                    .contiguous()?;
                let rt_pair_row = pair
                    .narrow(1, TASK_RT, 1)?
                    .narrow(2, TASK_COUNT, model.config.max_sequence_len)?
                    .contiguous()?;
                let invariant = vec![
                    bits(&output.rt)?,
                    bits(&rt_embedding)?,
                    bits(&peptide_embedding)?,
                    bits(&residue_embeddings)?,
                    bits(&residue_pair)?,
                    bits(&rt_pair_row)?,
                ];
                match &reference {
                    None => reference = Some((invariant, output.ccs, output.ms2)),
                    Some((expected, ccs, ms2)) => {
                        for (index, (got, want)) in invariant.iter().zip(expected).enumerate() {
                            assert_eq!(got, want, "context-free tensor {index} changed bits");
                        }
                        // (b) CCS and MS2 still respond to precursor context.
                        let ccs_delta =
                            (&output.ccs - ccs)?.abs()?.max_all()?.to_scalar::<f32>()?;
                        let ms2_delta =
                            (&output.ms2 - ms2)?.abs()?.max_all()?.to_scalar::<f32>()?;
                        assert!(ccs_delta > 1.0e-5, "CCS ignored context ({ccs_delta})");
                        assert!(ms2_delta > 1.0e-6, "MS2 ignored context ({ms2_delta})");
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn legacy_pair_model_rt_still_depends_on_context() -> Result<()> {
        // Guards the test above against passing vacuously: with the flag off the historical
        // trunk leaks charge into RT and the residue embeddings.
        let (model, _varmap) = deterministic_pair_model(false, SpecialistConfig::default())?;
        let batch = context_test_batch(&model.config)?;
        let contexts = invariance_contexts()?;
        let first = model.forward_t(&batch, &contexts[1], false)?;
        let second = model.forward_t(&batch, &contexts[2], false)?;
        assert_ne!(bits(&first.rt)?, bits(&second.rt)?);
        assert_ne!(
            bits(&first.foundation.residue_embeddings)?,
            bits(&second.foundation.residue_embeddings)?
        );
        Ok(())
    }

    /// Golden outputs of the historical (flag-off) pair model on fixed deterministic weights.
    ///
    /// The values were produced by `origin/develop` before `charge_invariant_rt` existed and
    /// matched this branch bit for bit on x86_64. The tolerance only absorbs CPU-kernel
    /// differences between machines; any semantic change to the legacy path breaks it.
    #[test]
    fn legacy_pair_model_matches_pre_flag_golden_outputs() -> Result<()> {
        let (model, _varmap) = deterministic_pair_model(false, SpecialistConfig::default())?;
        let batch = context_test_batch(&model.config)?;
        let mut observed = Vec::new();
        for context in invariance_contexts()? {
            let output = model.forward_t(&batch, &context, false)?;
            observed.extend(output.rt.flatten_all()?.to_vec1::<f32>()?);
            observed.extend(output.ccs.flatten_all()?.to_vec1::<f32>()?);
            observed.push(output.ms2.sum_all()?.to_scalar::<f32>()?);
            observed.push(
                output
                    .foundation
                    .residue_embeddings
                    .sum_all()?
                    .to_scalar::<f32>()?,
            );
        }
        println!("LEGACY_GOLDEN {:?}", observed);
        println!(
            "LEGACY_GOLDEN_BITS {:?}",
            observed.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        let golden = LEGACY_PAIR_MODEL_GOLDEN_BITS.map(f32::from_bits);
        assert_eq!(observed.len(), golden.len());
        for (index, (got, want)) in observed.iter().zip(golden).enumerate() {
            let tolerance = 1.0e-5 * want.abs().max(1.0);
            assert!(
                (got - want).abs() <= tolerance,
                "legacy output {index} drifted: got {got}, golden {want}"
            );
        }
        Ok(())
    }

    /// `f32` bit patterns printed by `origin/develop` (a0a0374) for the test above.
    const LEGACY_PAIR_MODEL_GOLDEN_BITS: [u32; 24] = [
        3118290048, 3120023040, 3171543891, 3171713614, 1085263163, 3231145634, 3157902368,
        3159323240, 1029052806, 1028610362, 1085124320, 3231120621, 3158597752, 3159153036,
        1029058084, 1028811712, 1085127756, 3231137039, 3165127264, 3165561032, 1028661008,
        1028486636, 1085106515, 3231127850,
    ];

    #[test]
    fn pair_task_model_forward_shapes_are_consistent() -> Result<()> {
        let device = Device::Cpu;
        let config = smoke_config();
        let featurizer = PeptideGraphFeaturizer::new(config.clone())?;
        let mut modified = Peptidoform::unmodified("PEPTIDE");
        modified
            .modifications
            .push(Modification::mass_delta(2, 15.9949));
        let batch = featurizer.featurize(&[modified, Peptidoform::unmodified("ACDK")], &device)?;
        let context = PrecursorContextBatch::unknown(2, &device)?;
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &device);
        let model =
            PairTaskPeptideModel::new(config.clone(), SpecialistConfig::default(), true, vb)?;
        let (output, auxiliaries) = model.forward_with_auxiliaries_t(&batch, &context, false)?;
        let auxiliaries = auxiliaries.expect("enabled pair/chemistry heads");
        assert_eq!(
            auxiliaries.pair_logits.dims4()?,
            (2, config.max_sequence_len, config.max_sequence_len, 6)
        );
        assert_eq!(auxiliaries.chemistry_summary.dims2()?, (2, 8));
        assert_eq!(
            auxiliaries.conformation_proxy.as_ref().unwrap().dims2()?,
            (2, 14)
        );

        assert_eq!(output.rt.dims2()?, (2, 1));
        assert_eq!(output.ccs.dims2()?, (2, 1));
        assert_eq!(
            output.ms2.dims3()?,
            (2, config.max_sequence_len - 1, config.ms2_fragment_channels)
        );
        assert_eq!(
            output.foundation.residue_embeddings.dims3()?,
            (2, config.max_sequence_len, config.model_dim)
        );
        assert_eq!(
            output.contrastive_projection.dims2()?,
            (2, config.contrastive_dim)
        );
        Ok(())
    }
}
