//! Attention across the fragment slots of a window.
//!
//! Scores get an additive bias `log(library fraction + 1e-4)` per key, so fragments the library
//! expects to be intense weigh more and empty slots (library intensity 0) are nearly masked.

use candle_core::{Module, Result, Tensor};
use candle_nn::{layer_norm, linear, ops::softmax_last_dim, LayerNorm, Linear, VarBuilder};

use crate::config::ModelConfig;

pub const LAYER_NORM_EPS: f64 = 1e-5;

pub struct FragmentAttention {
    pub q: Linear,
    pub k: Linear,
    pub v: Linear,
    pub o: Linear,
    pub ln1: LayerNorm,
    pub ff1: Linear,
    pub ff2: Linear,
    pub ln2: LayerNorm,
    scale: f64,
}

impl FragmentAttention {
    pub fn new(cfg: &ModelConfig, vb: VarBuilder) -> Result<Self> {
        let d = cfg.d_model;
        Ok(Self {
            q: linear(d, d, vb.pp("q"))?,
            k: linear(d, d, vb.pp("k"))?,
            v: linear(d, d, vb.pp("v"))?,
            o: linear(d, d, vb.pp("o"))?,
            ln1: layer_norm(d, LAYER_NORM_EPS, vb.pp("ln1"))?,
            ff1: linear(d, cfg.ff, vb.pp("ff1"))?,
            ff2: linear(cfg.ff, d, vb.pp("ff2"))?,
            ln2: layer_norm(d, LAYER_NORM_EPS, vb.pp("ln2"))?,
            scale: 1.0 / (d as f64).sqrt(),
        })
    }

    /// `x [B,12,d]`, `bias [B,1,12]` -> `[B,12,d]` (post-norm residual block).
    pub fn forward(&self, x: &Tensor, bias: &Tensor) -> Result<Tensor> {
        let q = self.q.forward(x)?;
        let k = self.k.forward(x)?;
        let v = self.v.forward(x)?;
        let scores =
            (q.matmul(&k.transpose(1, 2)?.contiguous()?)? * self.scale)?.broadcast_add(bias)?;
        let attn = softmax_last_dim(&scores)?;
        let a = self.o.forward(&attn.matmul(&v)?)?;
        let x = self.ln1.forward(&(x + a)?)?;
        let f = self.ff2.forward(&self.ff1.forward(&x)?.gelu_erf()?)?;
        self.ln2.forward(&(x + f)?)
    }
}

/// Library-intensity bias `[B,1,12]` from `fmeta [B,12,5]` (column 0 = library intensity).
pub fn library_bias(fmeta: &Tensor) -> Result<Tensor> {
    let lib = fmeta.narrow(2, 0, 1)?.squeeze(2)?.relu()?;
    let total = (lib.sum_keepdim(1)? + 1e-6)?;
    (lib.broadcast_div(&total)? + 1e-4)?.log()?.unsqueeze(1)
}
