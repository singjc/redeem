//! Candle layers used by the hierarchical graph/Transformer encoder.

use candle_core::{DType, Module, ModuleT, Result, Tensor, D};
use candle_nn::{self as nn, ops, Dropout, VarBuilder};

use super::acquisition_context::FoundationInstrumentContextSpec;
use redeem_nn::layers::{linear, LayerNorm, Linear, MultiHeadSelfAttention};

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

/// One residual graph-message-passing layer operating on dense residue graphs.
#[derive(Clone)]
pub struct GraphMessageLayer {
    self_projection: Linear,
    neighbor_projection: Linear,
    output_projection: Linear,
    norm: LayerNorm,
}

impl GraphMessageLayer {
    /// Build one graph layer.
    pub fn new(hidden_dim: usize, vb: VarBuilder<'_>) -> Result<Self> {
        Ok(Self {
            self_projection: linear(hidden_dim, hidden_dim, vb.pp("self"))?,
            neighbor_projection: linear(hidden_dim, hidden_dim, vb.pp("neighbor"))?,
            output_projection: linear(hidden_dim, hidden_dim, vb.pp("output"))?,
            norm: LayerNorm::new(hidden_dim, 1e-5, vb.pp("norm"))?,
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

/// Pre-norm Transformer encoder block for peptide-level sequence modelling.
#[derive(Clone)]
pub struct PeptideTransformerBlock {
    attention_norm: LayerNorm,
    attention: MultiHeadSelfAttention,
    feed_forward_norm: LayerNorm,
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
            attention_norm: LayerNorm::new(model_dim, 1e-5, vb.pp("attention_norm"))?,
            attention: MultiHeadSelfAttention::new(model_dim, num_heads, vb.pp("attention"))?,
            feed_forward_norm: LayerNorm::new(model_dim, 1e-5, vb.pp("ff_norm"))?,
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
