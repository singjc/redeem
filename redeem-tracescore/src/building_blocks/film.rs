//! FiLM conditioning on run descriptors: `z * (1 + gamma(run)) + beta(run)`.

use candle_core::{Module, Result, Tensor};
use candle_nn::{linear, Linear, VarBuilder};

pub struct Film {
    pub proj: Linear,
    width: usize,
}

impl Film {
    pub fn new(runs: usize, width: usize, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            proj: linear(runs, 2 * width, vb.pp("proj"))?,
            width,
        })
    }

    /// `z [B,width]`, normalised `run [B,R]` -> `[B,width]`.
    pub fn forward(&self, z: &Tensor, run: &Tensor) -> Result<Tensor> {
        let p = self.proj.forward(run)?;
        let gamma = (p.narrow(1, 0, self.width)? + 1.0)?;
        let beta = p.narrow(1, self.width, self.width)?;
        (z * gamma)? + beta
    }
}
