//! MS1 branch: one convolution over the MS1 channels, then a projection.

use candle_core::{Module, Result, Tensor};
use candle_nn::{conv1d, linear, Conv1d, Conv1dConfig, Linear, VarBuilder};

use crate::config::ModelConfig;
use crate::{MS1_CHANNELS, RT_BINS};

pub struct Ms1Branch {
    pub conv: Conv1d,
    pub proj: Linear,
}

impl Ms1Branch {
    pub fn new(cfg: &ModelConfig, vb: VarBuilder) -> Result<Self> {
        let conv = Conv1dConfig {
            padding: cfg.kernel / 2,
            ..Default::default()
        };
        Ok(Self {
            conv: conv1d(
                MS1_CHANNELS,
                cfg.ms1_channels,
                cfg.kernel,
                conv,
                vb.pp("conv"),
            )?,
            proj: linear(cfg.ms1_channels * RT_BINS, cfg.context, vb.pp("proj"))?,
        })
    }

    /// `ms1 [B,3,32]` -> `[B,context]`.
    pub fn forward(&self, ms1: &Tensor) -> Result<Tensor> {
        let x = self.conv.forward(ms1)?.gelu_erf()?.flatten_from(1)?;
        self.proj.forward(&x)?.gelu_erf()
    }
}
