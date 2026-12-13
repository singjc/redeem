//! Candle layers used by the hierarchical graph/Transformer encoder.

use candle_core::{DType, Module, ModuleT, Result, Tensor, D};
use candle_nn::{self as nn, ops, Dropout, VarBuilder};

use super::acquisition_context::FoundationInstrumentContextSpec;

/// Drop-in for `candle_nn::Linear` (same constructors, same `weight`/`bias` names).
///
/// candle's 3D/4D path broadcasts the weight per batch item and repacks it on every
/// call. For inference weights (not trainable `Var`s) this flattens the input to 2D
/// and multiplies by a weight transposed once at load: identical math, fewer copies.
/// Trainable weights keep candle's path so autograd behaves exactly as before.
#[derive(Clone, Debug)]
pub struct Linear {
    inner: candle_nn::Linear,
    weight_t: Option<Tensor>,
}

impl Linear {
    pub fn new(weight: Tensor, bias: Option<Tensor>) -> Self {
        let weight_t = (!weight.is_variable())
            .then(|| weight.t().and_then(|w| w.contiguous()).ok())
            .flatten();
        Self {
            inner: candle_nn::Linear::new(weight, bias),
            weight_t,
        }
    }

    pub fn weight(&self) -> &Tensor {
        self.inner.weight()
    }

    pub fn bias(&self) -> Option<&Tensor> {
        self.inner.bias()
    }
}

impl Module for Linear {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let Some(weight_t) = &self.weight_t else {
            return self.inner.forward(x);
        };
        let dims = x.dims();
        let (in_dim, out_dim) = weight_t.dims2()?;
        let rows = x.elem_count() / in_dim;
        // 2D inputs already take candle's direct path. Single-row products pick a
        // different gemm kernel for a contiguous weight (changes float summation order),
        // so they stay on candle's path too, keeping outputs bit-identical.
        if dims.len() < 3 || rows <= 1 {
            return self.inner.forward(x);
        }
        let y = x.contiguous()?.reshape((rows, in_dim))?.matmul(weight_t)?;
        let y = match self.inner.bias() {
            Some(bias) => y.broadcast_add(bias)?,
            None => y,
        };
        let mut out = dims.to_vec();
        *out.last_mut().expect("rank >= 2") = out_dim;
        y.reshape(out)
    }
}

/// `candle_nn::linear` returning the fast [`Linear`].
pub fn linear(in_dim: usize, out_dim: usize, vb: VarBuilder) -> Result<Linear> {
    let l = nn::linear(in_dim, out_dim, vb)?;
    Ok(Linear::new(l.weight().clone(), l.bias().cloned()))
}

/// `candle_nn::linear_no_bias` returning the fast [`Linear`].
pub fn linear_no_bias(in_dim: usize, out_dim: usize, vb: VarBuilder) -> Result<Linear> {
    let l = nn::linear_no_bias(in_dim, out_dim, vb)?;
    Ok(Linear::new(l.weight().clone(), None))
}

/// Instrument embedding, optionally factorized over structured instrument-context components.
///
/// Without a [`FoundationInstrumentContextSpec`] this is the historical `nn::embedding` with the
/// same `weight` variable. With a spec, `weight` becomes a zero-initialized per-context residual
/// and each component `k` (model, series, vendor, analyzer, ...) owns `factor{k}.weight`; the
/// embedding of context `i` is `weight[i] + sum_k factor{k}.weight[components[i][k]]`. Related
/// contexts therefore share parameters, and [`fold_instrument_context_tensors`] collapses the
/// factors back into one plain table for export.
#[derive(Clone)]
pub struct InstrumentContextEmbedding {
    base: nn::Embedding,
    factors: Vec<nn::Embedding>,
    index: Option<Tensor>,
}

impl InstrumentContextEmbedding {
    pub fn new(
        vocab_size: usize,
        dim: usize,
        spec: Option<&FoundationInstrumentContextSpec>,
        vb: VarBuilder,
    ) -> Result<Self> {
        let Some(spec) = spec else {
            return Ok(Self {
                base: nn::embedding(vocab_size, dim, vb)?,
                factors: Vec::new(),
                index: None,
            });
        };
        spec.validate(vocab_size).map_err(candle_core::Error::Msg)?;
        let base = vb.get_with_hints((vocab_size, dim), "weight", nn::Init::Const(0.0))?;
        let stdev = (1.0 / spec.component_cardinalities.len() as f64).sqrt();
        let factors = spec
            .component_cardinalities
            .iter()
            .enumerate()
            .map(|(k, &cardinality)| {
                let weight = vb.pp(format!("factor{k}")).get_with_hints(
                    (cardinality, dim),
                    "weight",
                    nn::Init::Randn { mean: 0.0, stdev },
                )?;
                Ok(nn::Embedding::new(weight, dim))
            })
            .collect::<Result<Vec<_>>>()?;
        let flat: Vec<u32> = spec.components.iter().flatten().copied().collect();
        let index = Tensor::from_vec(flat, (vocab_size, factors.len()), vb.device())?;
        Ok(Self {
            base: nn::Embedding::new(base, dim),
            factors,
            index: Some(index),
        })
    }
}

impl Module for InstrumentContextEmbedding {
    fn forward(&self, ids: &Tensor) -> Result<Tensor> {
        let mut out = self.base.forward(ids)?;
        if let Some(index) = &self.index {
            let rows = index.index_select(&ids.flatten_all()?, 0)?;
            for (k, factor) in self.factors.iter().enumerate() {
                let component = rows.narrow(1, k, 1)?.flatten_all()?.reshape(ids.shape())?;
                out = (out + factor.forward(&component)?)?;
            }
        }
        Ok(out)
    }
}

/// Variable-name stems of every instrument-context embedding table in the model
/// (`context.instrument`, `task.ms2_instrument_embedding`, specialist `instrument_embedding`).
pub const INSTRUMENT_CONTEXT_TABLE_SUFFIXES: [&str; 2] =
    ["context.instrument", "instrument_embedding"];

/// Which instrument contexts each of a checkpoint's factorized instrument tables was trained on.
///
/// Context base rows ([`InstrumentContextEmbedding`]) are zero-initialised and receive gradient
/// only from records carrying that context (directly or through context dropout), so a context
/// is trained in a table when its base row there is non-zero. Tables train separately (e.g. an
/// RT-only context reaches the encoder's table but not the MS2 specialist's), so flags are kept
/// per table, as `(table base name, flags)` in name order. Tables with no trained row are unused
/// by the model and are left out. Returns `None` when no factorized table is present. Feed the
/// flags to [`FoundationInstrumentContextSpec::trained_inference_ids_per_table`].
pub fn trained_instrument_contexts(
    tensors: &std::collections::HashMap<String, Tensor>,
    vocab_size: usize,
) -> Result<Option<Vec<(String, Vec<bool>)>>> {
    let bases: std::collections::BTreeSet<String> = tensors
        .keys()
        .filter_map(|name| {
            let stem = name.strip_suffix(".weight").unwrap_or(name);
            let (base, k) = stem.rsplit_once(".factor")?;
            k.parse::<usize>().ok().map(|_| base.to_owned())
        })
        .collect();
    if bases.is_empty() {
        return Ok(None);
    }
    let mut tables = Vec::new();
    for base in &bases {
        let table = [format!("{base}.weight"), base.clone()]
            .into_iter()
            .find_map(|name| tensors.get(&name))
            .ok_or_else(|| {
                candle_core::Error::Msg(format!("missing base table `{base}` for its factors"))
            })?;
        let (rows, _) = table.dims2()?;
        if rows != vocab_size {
            return Err(candle_core::Error::Msg(format!(
                "instrument table `{base}` has {rows} rows, expected {vocab_size}"
            )));
        }
        let flags: Vec<bool> = table
            .to_dtype(DType::F32)?
            .abs()?
            .sum(1)?
            .to_vec1::<f32>()?
            .into_iter()
            .map(|v| v > 0.0)
            .collect();
        if flags.iter().any(|&t| t) {
            tables.push((base.clone(), flags));
        }
    }
    Ok(Some(tables))
}

/// Collapse factorized instrument-context tables into their plain base tables.
///
/// Every instrument table (see [`INSTRUMENT_CONTEXT_TABLE_SUFFIXES`]; `<base>.weight`, or `<base>`
/// in exporter namespaces that drop the suffix) must come with all `<base>.factor{k}[.weight]`
/// tensors. The base becomes `base[i] + sum_k factor_k[components[i][k]]` and the factors are
/// removed, so exporters see the historical single-table layout. With `apply_inference_alias`,
/// row `i` then reads context `inference_ids[i]` (name-indexed exports). Nothing is modified
/// unless every table folds. Returns the number of folded tables.
pub fn fold_instrument_context_tensors(
    tensors: &mut std::collections::HashMap<String, Tensor>,
    spec: &FoundationInstrumentContextSpec,
    apply_inference_alias: bool,
) -> Result<usize> {
    let stem = |name: &str| name.strip_suffix(".weight").unwrap_or(name).to_owned();
    let mut bases: std::collections::BTreeSet<String> = tensors
        .keys()
        .filter_map(|name| {
            let (base, k) = stem(name)
                .rsplit_once(".factor")
                .map(|(b, k)| (b.to_owned(), k.to_owned()))?;
            k.parse::<usize>().ok().map(|_| base)
        })
        .collect();
    bases.extend(tensors.keys().map(|name| stem(name)).filter(|stem| {
        INSTRUMENT_CONTEXT_TABLE_SUFFIXES
            .iter()
            .any(|suffix| stem.ends_with(suffix))
    }));
    let flat: Vec<u32> = spec.components.iter().flatten().copied().collect();
    let k_count = spec.component_cardinalities.len();
    let mut folded_tables = Vec::with_capacity(bases.len());
    let mut consumed = Vec::new();
    for base in &bases {
        let base_name = [format!("{base}.weight"), base.clone()]
            .into_iter()
            .find(|name| tensors.contains_key(name))
            .ok_or_else(|| {
                candle_core::Error::Msg(format!("missing base table `{base}` for factor fold"))
            })?;
        let mut folded = tensors[&base_name].clone();
        let index = Tensor::from_vec(
            flat.clone(),
            (spec.components.len(), k_count),
            folded.device(),
        )?;
        for k in 0..k_count {
            let factor_name = [
                format!("{base}.factor{k}.weight"),
                format!("{base}.factor{k}"),
            ]
            .into_iter()
            .find(|name| tensors.contains_key(name))
            .ok_or_else(|| {
                candle_core::Error::Msg(format!(
                    "structured instrument table `{base}` is missing `{base}.factor{k}`"
                ))
            })?;
            let component = index.narrow(1, k, 1)?.flatten_all()?;
            folded = (folded + tensors[&factor_name].index_select(&component, 0)?)?;
            consumed.push(factor_name);
        }
        if apply_inference_alias && !spec.inference_ids.is_empty() {
            // Exported tables are indexed by name; bare instrument names read their alias row.
            let alias = Tensor::new(spec.inference_ids.as_slice(), folded.device())?;
            folded = folded.index_select(&alias, 0)?;
        }
        folded_tables.push((base_name, folded));
    }
    for name in consumed {
        tensors.remove(&name);
    }
    let count = folded_tables.len();
    tensors.extend(folded_tables);
    Ok(count)
}

/// Opt-in for [`FoundationLayerNorm`]'s fused inference kernel. Off by default so
/// outputs stay bit-identical; set once at process start (e.g. by a CLI flag).
static FUSED_LAYER_NORM: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Enable or disable the fused LayerNorm inference kernel process-wide.
pub fn set_fused_layer_norm(enabled: bool) {
    FUSED_LAYER_NORM.store(enabled, std::sync::atomic::Ordering::Relaxed);
}

fn fused_layer_norm_enabled() -> bool {
    FUSED_LAYER_NORM.load(std::sync::atomic::Ordering::Relaxed)
}

/// Differentiable LayerNorm for foundation training on Candle 0.8.x.
///
/// Candle 0.8.x fused `LayerNorm` uses a forward-only custom op that can sever
/// autograd upstream. This implementation uses ordinary tensor operations while
/// retaining the exact historical `weight`/`bias` parameter names and shapes.
#[derive(Clone)]
pub struct FoundationLayerNorm {
    weight: Tensor,
    bias: Tensor,
    eps: f64,
}

impl FoundationLayerNorm {
    /// Construct a checkpoint-compatible differentiable LayerNorm.
    pub fn new(size: usize, eps: f64, vb: VarBuilder<'_>) -> Result<Self> {
        Ok(Self {
            weight: vb.get_with_hints(size, "weight", nn::Init::Const(1.0))?,
            bias: vb.get_with_hints(size, "bias", nn::Init::Const(0.0))?,
            eps,
        })
    }
}

impl Module for FoundationLayerNorm {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        // Inference (non-Var weights, opt-in): candle's fused row kernel, ~6x faster on
        // the pair grid. It has no autograd in candle 0.8 and reorders the float sum
        // (~1e-6 relative), so training and the default path keep the op-by-op form.
        if fused_layer_norm_enabled() && !self.weight.is_variable() && !xs.track_op() {
            return ops::layer_norm(&xs.contiguous()?, &self.weight, &self.bias, self.eps as f32);
        }
        let mean = xs.mean_keepdim(D::Minus1)?;
        let centered = xs.broadcast_sub(&mean)?;
        let variance = centered.sqr()?.mean_keepdim(D::Minus1)?;
        let denominator = (variance + self.eps)?.sqrt()?;
        let normalized = centered.broadcast_div(&denominator)?;
        normalized
            .broadcast_mul(&self.weight)?
            .broadcast_add(&self.bias)
    }
}

/// One residual graph-message-passing layer operating on dense residue graphs.
#[derive(Clone)]
pub struct GraphMessageLayer {
    self_projection: Linear,
    neighbor_projection: Linear,
    output_projection: Linear,
    norm: FoundationLayerNorm,
}

impl GraphMessageLayer {
    /// Build one graph layer.
    pub fn new(hidden_dim: usize, vb: VarBuilder<'_>) -> Result<Self> {
        Ok(Self {
            self_projection: linear(hidden_dim, hidden_dim, vb.pp("self"))?,
            neighbor_projection: linear(hidden_dim, hidden_dim, vb.pp("neighbor"))?,
            output_projection: linear(hidden_dim, hidden_dim, vb.pp("output"))?,
            norm: FoundationLayerNorm::new(hidden_dim, 1e-5, vb.pp("norm"))?,
        })
    }

    /// Apply adjacency-normalized message passing.
    pub fn forward(
        &self,
        hidden: &Tensor,
        adjacency: &Tensor,
        atom_mask: &Tensor,
    ) -> Result<Tensor> {
        let (n_graphs, n_atoms, hidden_dim) = hidden.dims3()?;
        let degrees = adjacency.sum_keepdim(2)?.clamp(1e-6, f64::INFINITY)?;
        let normalized = adjacency.broadcast_div(&degrees)?;
        let neighbor_state = normalized.matmul(hidden)?;
        let self_state = self.self_projection.forward(hidden)?;
        let neighbor_state = self.neighbor_projection.forward(&neighbor_state)?;
        let update = (self_state + neighbor_state)?.relu()?;
        let update = self.output_projection.forward(&update)?;
        let hidden = self.norm.forward(&(hidden + update)?)?;
        let mask = atom_mask
            .reshape((n_graphs, n_atoms, 1))?
            .broadcast_as((n_graphs, n_atoms, hidden_dim))?;
        hidden.broadcast_mul(&mask)
    }
}

/// Multi-head self-attention used by the peptide Transformer.
#[derive(Clone)]
pub struct MultiHeadSelfAttention {
    query: Linear,
    key: Linear,
    value: Linear,
    output: Linear,
    num_heads: usize,
    head_dim: usize,
}

impl MultiHeadSelfAttention {
    /// Build a self-attention layer.
    pub fn new(model_dim: usize, num_heads: usize, vb: VarBuilder<'_>) -> Result<Self> {
        let head_dim = model_dim / num_heads;
        Ok(Self {
            query: linear_no_bias(model_dim, model_dim, vb.pp("query"))?,
            key: linear_no_bias(model_dim, model_dim, vb.pp("key"))?,
            value: linear_no_bias(model_dim, model_dim, vb.pp("value"))?,
            output: linear(model_dim, model_dim, vb.pp("output"))?,
            num_heads,
            head_dim,
        })
    }

    /// Apply bidirectional masked self-attention to `[batch, sequence, model_dim]` states.
    pub fn forward(&self, hidden: &Tensor, residue_mask: &Tensor) -> Result<Tensor> {
        self.forward_with_causal_mask(hidden, residue_mask, false)
    }

    /// Apply strict left-to-right causal self-attention.
    ///
    /// Query position `i` may attend only to key positions `<= i`; padding keys are
    /// still masked by `residue_mask`. This is used by the spectrum-conditioned
    /// next-token lane and deliberately leaves the historical bidirectional path
    /// unchanged.
    pub fn forward_causal(&self, hidden: &Tensor, residue_mask: &Tensor) -> Result<Tensor> {
        self.forward_with_causal_mask(hidden, residue_mask, true)
    }

    fn forward_with_causal_mask(
        &self,
        hidden: &Tensor,
        residue_mask: &Tensor,
        causal: bool,
    ) -> Result<Tensor> {
        let (batch, sequence, model_dim) = hidden.dims3()?;
        let q = self
            .query
            .forward(hidden)?
            .reshape((batch, sequence, self.num_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let k = self
            .key
            .forward(hidden)?
            .reshape((batch, sequence, self.num_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let v = self
            .value
            .forward(hidden)?
            .reshape((batch, sequence, self.num_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;

        // `transpose` creates a strided view. Candle's CPU batched matmul
        // requires contiguous Q/K storage for this layout, so materialize the
        // transposed key view before computing attention scores. This matters
        // in particular for batch sizes greater than one.
        let key_transposed = k.transpose(2, 3)?.contiguous()?;
        let scores = q
            .matmul(&key_transposed)?
            .affine(1.0 / (self.head_dim as f64).sqrt(), 0.0)?;
        // Candle's ordinary tensor addition requires equal shapes and does not
        // implicitly broadcast. Expand the key mask explicitly from
        // `[batch, 1, 1, sequence]` to the attention-score shape before
        // applying it.
        let key_mask = residue_mask
            .affine(-1.0, 1.0)?
            .affine(-10_000.0, 0.0)?
            .unsqueeze(1)?
            .unsqueeze(1)?
            .broadcast_as((batch, self.num_heads, sequence, sequence))?;
        let mut masked_scores = (scores + key_mask)?;
        if causal {
            let mut causal_values = vec![0.0f32; sequence * sequence];
            for query in 0..sequence {
                for key in (query + 1)..sequence {
                    causal_values[query * sequence + key] = -10_000.0;
                }
            }
            let causal_mask =
                Tensor::from_vec(causal_values, (1, 1, sequence, sequence), hidden.device())?
                    .broadcast_as((batch, self.num_heads, sequence, sequence))?;
            masked_scores = (masked_scores + causal_mask)?;
        }
        let probabilities = ops::softmax(&masked_scores, D::Minus1)?;
        let context = probabilities
            .matmul(&v)?
            .transpose(1, 2)?
            .reshape((batch, sequence, model_dim))?;
        self.output.forward(&context)
    }
}

/// Multi-head cross-attention from a query sequence into an encoded memory.
#[derive(Clone)]
pub struct MultiHeadCrossAttention {
    query: Linear,
    key: Linear,
    value: Linear,
    output: Linear,
    num_heads: usize,
    head_dim: usize,
}

impl MultiHeadCrossAttention {
    /// Build a cross-attention layer.
    pub fn new(model_dim: usize, num_heads: usize, vb: VarBuilder<'_>) -> Result<Self> {
        let head_dim = model_dim / num_heads;
        Ok(Self {
            query: linear_no_bias(model_dim, model_dim, vb.pp("query"))?,
            key: linear_no_bias(model_dim, model_dim, vb.pp("key"))?,
            value: linear_no_bias(model_dim, model_dim, vb.pp("value"))?,
            output: linear(model_dim, model_dim, vb.pp("output"))?,
            num_heads,
            head_dim,
        })
    }

    /// Attend from `[batch, query_len, model_dim]` into
    /// `[batch, memory_len, model_dim]` using `memory_mask` as the key mask.
    pub fn forward(
        &self,
        query_hidden: &Tensor,
        memory: &Tensor,
        memory_mask: &Tensor,
    ) -> Result<Tensor> {
        let (batch, query_len, model_dim) = query_hidden.dims3()?;
        let (memory_batch, memory_len, memory_dim) = memory.dims3()?;
        if batch != memory_batch || model_dim != memory_dim {
            candle_core::bail!(
                "cross-attention shape mismatch: query [{batch}, {query_len}, {model_dim}], memory [{memory_batch}, {memory_len}, {memory_dim}]"
            );
        }
        let q = self
            .query
            .forward(query_hidden)?
            .reshape((batch, query_len, self.num_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let k = self
            .key
            .forward(memory)?
            .reshape((batch, memory_len, self.num_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let v = self
            .value
            .forward(memory)?
            .reshape((batch, memory_len, self.num_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;

        let key_transposed = k.transpose(2, 3)?.contiguous()?;
        let scores = q
            .matmul(&key_transposed)?
            .affine(1.0 / (self.head_dim as f64).sqrt(), 0.0)?;
        let key_mask = memory_mask
            .affine(-1.0, 1.0)?
            .affine(-10_000.0, 0.0)?
            .unsqueeze(1)?
            .unsqueeze(1)?
            .broadcast_as((batch, self.num_heads, query_len, memory_len))?;
        let probabilities = ops::softmax(&(scores + key_mask)?, D::Minus1)?;
        let context = probabilities
            .matmul(&v)?
            .transpose(1, 2)?
            .reshape((batch, query_len, model_dim))?;
        self.output.forward(&context)
    }
}

/// Pre-norm Transformer encoder block for peptide-level sequence modelling.
#[derive(Clone)]
pub struct PeptideTransformerBlock {
    attention_norm: FoundationLayerNorm,
    attention: MultiHeadSelfAttention,
    feed_forward_norm: FoundationLayerNorm,
    feed_forward_in: Linear,
    feed_forward_out: Linear,
    dropout: Dropout,
}

impl PeptideTransformerBlock {
    /// Build one peptide Transformer block.
    pub fn new(
        model_dim: usize,
        num_heads: usize,
        ff_dim: usize,
        dropout: f32,
        vb: VarBuilder<'_>,
    ) -> Result<Self> {
        Ok(Self {
            attention_norm: FoundationLayerNorm::new(model_dim, 1e-5, vb.pp("attention_norm"))?,
            attention: MultiHeadSelfAttention::new(model_dim, num_heads, vb.pp("attention"))?,
            feed_forward_norm: FoundationLayerNorm::new(model_dim, 1e-5, vb.pp("ff_norm"))?,
            feed_forward_in: linear(model_dim, ff_dim, vb.pp("ff_in"))?,
            feed_forward_out: linear(ff_dim, model_dim, vb.pp("ff_out"))?,
            dropout: Dropout::new(dropout),
        })
    }

    /// Forward pass with explicit training/evaluation dropout behavior.
    pub fn forward_t(&self, hidden: &Tensor, residue_mask: &Tensor, train: bool) -> Result<Tensor> {
        let normalized = self.attention_norm.forward(hidden)?;
        let attention = self.attention.forward(&normalized, residue_mask)?;
        let hidden = (hidden + self.dropout.forward_t(&attention, train)?)?;

        let normalized = self.feed_forward_norm.forward(&hidden)?;
        let ff = self.feed_forward_in.forward(&normalized)?.relu()?;
        let ff = self.feed_forward_out.forward(&ff)?;
        let hidden = (hidden + self.dropout.forward_t(&ff, train)?)?;

        let (batch, sequence, model_dim) = hidden.dims3()?;
        let mask = residue_mask
            .unsqueeze(2)?
            .broadcast_as((batch, sequence, model_dim))?;
        hidden.broadcast_mul(&mask)
    }
}

#[cfg(test)]
mod gradient_tests {
    use super::*;
    use candle_core::{DType, Device};
    use candle_nn::{linear, VarBuilder, VarMap};

    #[test]
    fn differentiable_layer_norm_propagates_to_upstream_linear() -> Result<()> {
        let device = Device::Cpu;
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &device);
        let upstream = linear(4, 4, vb.pp("upstream"))?;
        let norm = FoundationLayerNorm::new(4, 1e-5, vb.pp("norm"))?;
        let input = Tensor::new(&[[1.0f32, 2.0, 4.0, 8.0], [2.0, 3.0, 5.0, 7.0]], &device)?;
        let hidden = upstream.forward(&input)?;
        let normalized = norm.forward(&hidden)?;
        let weights = Tensor::new(
            &[[1.0f32, -0.5, 0.25, 2.0], [-1.0, 0.75, 1.5, -0.25]],
            &device,
        )?;
        let loss = normalized.broadcast_mul(&weights)?.sum_all()?;
        let gradients = loss.backward()?;
        let data = varmap.data().lock().unwrap();
        let upstream_weight = data.get("upstream.weight").unwrap();
        let norm_weight = data.get("norm.weight").unwrap();
        let upstream_grad = gradients.get(upstream_weight).expect("upstream gradient");
        let norm_grad = gradients.get(norm_weight).expect("norm gradient");
        assert!(upstream_grad.sqr()?.sum_all()?.to_scalar::<f32>()? > 0.0);
        assert!(norm_grad.sqr()?.sum_all()?.to_scalar::<f32>()? > 0.0);
        Ok(())
    }

    #[test]
    fn causal_self_attention_prevents_future_token_access() -> Result<()> {
        let device = Device::Cpu;
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &device);
        let attention = MultiHeadSelfAttention::new(4, 1, vb.pp("attention"))?;
        let first = Tensor::new(
            &[[
                [1.0f32, 0.0, 0.5, -0.5],
                [0.0, 1.0, -0.5, 0.5],
                [0.5, 0.5, 1.0, 0.0],
                [0.25, -0.25, 0.0, 1.0],
            ]],
            &device,
        )?;
        let changed_future = Tensor::new(
            &[[
                [1.0f32, 0.0, 0.5, -0.5],
                [0.0, 1.0, -0.5, 0.5],
                [50.0, -40.0, 30.0, -20.0],
                [-70.0, 60.0, -50.0, 40.0],
            ]],
            &device,
        )?;
        let mask = Tensor::ones((1, 4), DType::F32, &device)?;

        let first_causal = attention.forward_causal(&first, &mask)?.to_vec3::<f32>()?;
        let changed_causal = attention
            .forward_causal(&changed_future, &mask)?
            .to_vec3::<f32>()?;
        for position in 0..2 {
            for dim in 0..4 {
                assert!(
                    (first_causal[0][position][dim] - changed_causal[0][position][dim]).abs()
                        < 1e-5,
                    "causal position {position} changed after future-token perturbation"
                );
            }
        }

        Ok(())
    }
}

#[cfg(test)]
mod fast_linear_tests {
    use super::Linear;
    use candle_core::{Device, Module, Tensor};

    /// The inference fast path must be bit-identical to candle's Linear and leave
    /// trainable (Var) weights on candle's autograd path.
    #[test]
    fn fast_linear_matches_candle_exactly() -> candle_core::Result<()> {
        let d = Device::Cpu;
        for (shape, i, o) in [
            (vec![2usize, 17, 17, 128], 128usize, 512usize),
            (vec![1, 17, 17, 512], 512, 128),
            (vec![3, 17, 320], 320, 1280),
            (vec![1, 1, 320], 320, 320),
            (vec![4, 320], 320, 320),
        ] {
            let w = Tensor::randn(0f32, 1.0, (o, i), &d)?;
            let b = Tensor::randn(0f32, 1.0, o, &d)?;
            let x = Tensor::randn(0f32, 1.0, shape.as_slice(), &d)?;
            let reference = candle_nn::Linear::new(w.clone(), Some(b.clone())).forward(&x)?;
            let fast = Linear::new(w, Some(b)).forward(&x)?;
            assert_eq!(fast.dims(), reference.dims());
            let diff = (fast - reference)?
                .abs()?
                .flatten_all()?
                .max(0)?
                .to_scalar::<f32>()?;
            assert_eq!(diff, 0.0, "shape {shape:?}");
        }
        let var = candle_core::Var::randn(0f32, 1.0, (8, 4), &d)?;
        assert!(Linear::new(var.as_tensor().clone(), None)
            .weight_t
            .is_none());
        Ok(())
    }
}
