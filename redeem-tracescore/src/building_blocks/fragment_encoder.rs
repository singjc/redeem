//! Fragment encoder: per-fragment convolutions over RT with ion mobility bins as channels, then a
//! projection to `d_model`, plus an embedding of the fragment metadata.

use candle_core::{Module, Result, Tensor};
use candle_nn::{conv1d, linear, Conv1d, Conv1dConfig, Linear, VarBuilder};

use crate::config::ModelConfig;
use crate::{FMETA, FRAGMENTS, IM_BINS, RT_BINS};

pub struct FragmentEncoder {
    pub conv1: Conv1d,
    pub conv2: Conv1d,
    pub proj: Linear,
    pub meta: Linear,
    width: usize,
}

impl FragmentEncoder {
    pub fn new(cfg: &ModelConfig, vb: VarBuilder) -> Result<Self> {
        let c = cfg.conv_channels;
        let conv = Conv1dConfig {
            padding: cfg.kernel / 2,
            ..Default::default()
        };
        Ok(Self {
            conv1: conv1d(IM_BINS, c, cfg.kernel, conv, vb.pp("conv1"))?,
            conv2: conv1d(
                c,
                c,
                cfg.kernel,
                Conv1dConfig {
                    stride: cfg.conv_stride,
                    ..conv
                },
                vb.pp("conv2"),
            )?,
            proj: linear(c * cfg.conv_bins(), cfg.d_model, vb.pp("proj"))?,
            meta: linear(FMETA, cfg.d_model, vb.pp("meta"))?,
            width: c * cfg.conv_bins(),
        })
    }

    /// `frag [B,12,32,8]`, normalised `fmeta [B,12,5]` -> `[B,12,d_model]`.
    pub fn forward(&self, frag: &Tensor, fmeta: &Tensor) -> Result<Tensor> {
        let b = frag.dim(0)?;
        let x =
            frag.permute((0, 1, 3, 2))?
                .contiguous()?
                .reshape((b * FRAGMENTS, IM_BINS, RT_BINS))?;
        let x = self.conv1.forward(&x)?.gelu_erf()?;
        let x = self.conv2.forward(&x)?.gelu_erf()?;
        let x = x.reshape((b, FRAGMENTS, self.width))?;
        self.proj.forward(&x)? + self.meta.forward(fmeta)?
    }
}
