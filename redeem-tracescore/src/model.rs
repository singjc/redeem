//! The TraceScore model.

use candle_core::{DType, Device, Module, Result, Tensor};
use candle_nn::{linear, ops::softmax_last_dim, Linear, VarBuilder};

use crate::building_blocks::{library_bias, Film, FragmentAttention, FragmentEncoder, Ms1Branch};
use crate::config::ModelConfig;
use crate::data::Inputs;

/// Normalisation constants as device tensors (not trained).
struct Norm {
    scalar_mean: Tensor,
    scalar_inv_std: Tensor,
    run_mean: Tensor,
    run_inv_std: Tensor,
    fmeta_mean: Tensor,
    fmeta_inv_std: Tensor,
}

pub struct TraceScoreModel {
    pub cfg: ModelConfig,
    pub encoder: FragmentEncoder,
    pub blocks: Vec<FragmentAttention>,
    pub ms1: Ms1Branch,
    pub context: Linear,
    pub film: Film,
    pub head1: Linear,
    pub head2: Linear,
    pub embed: Linear,
    norm: Norm,
}

impl TraceScoreModel {
    pub fn new(cfg: ModelConfig, vb: VarBuilder) -> Result<Self> {
        let device = vb.device().clone();
        let t = |v: &[f32]| Tensor::from_slice(v, v.len(), &device);
        let norm = Norm {
            scalar_mean: t(&cfg.scalar_mean)?,
            scalar_inv_std: t(&cfg.scalar_inv_std)?,
            run_mean: t(&cfg.run_mean)?,
            run_inv_std: t(&cfg.run_inv_std)?,
            fmeta_mean: t(&cfg.fmeta_mean)?,
            fmeta_inv_std: t(&cfg.fmeta_inv_std)?,
        };
        let blocks = (0..cfg.blocks)
            .map(|i| FragmentAttention::new(&cfg, vb.pp(format!("block{i}"))))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            encoder: FragmentEncoder::new(&cfg, vb.pp("encoder"))?,
            blocks,
            ms1: Ms1Branch::new(&cfg, vb.pp("ms1"))?,
            context: linear(cfg.scalars(), cfg.context, vb.pp("context"))?,
            film: Film::new(cfg.runs(), cfg.fused(), vb.pp("film"))?,
            head1: linear(cfg.fused(), cfg.head, vb.pp("head1"))?,
            head2: linear(cfg.head, 1, vb.pp("head2"))?,
            embed: linear(cfg.fused(), cfg.embedding, vb.pp("embed"))?,
            norm,
            cfg,
        })
    }

    /// Returns `(logit [B], embedding [B,E])`.
    pub fn forward(&self, x: &Inputs) -> Result<(Tensor, Tensor)> {
        let n = &self.norm;
        let bias = library_bias(&x.fmeta)?;
        let fmeta = x
            .fmeta
            .broadcast_sub(&n.fmeta_mean)?
            .broadcast_mul(&n.fmeta_inv_std)?;
        let mut h = self.encoder.forward(&x.frag, &fmeta)?;
        for block in &self.blocks {
            h = block.forward(&h, &bias)?;
        }
        let pooled = softmax_last_dim(&bias)?.matmul(&h)?.squeeze(1)?;
        let ms1 = self
            .ms1
            .forward(&(&x.ms1 * f64::from(self.cfg.ms1_scale))?)?;
        let scalars = x
            .scalars
            .broadcast_sub(&n.scalar_mean)?
            .broadcast_mul(&n.scalar_inv_std)?;
        let context = self.context.forward(&scalars)?.gelu_erf()?;
        let z = Tensor::cat(&[&pooled, &ms1, &context], 1)?;
        let run = x
            .run
            .broadcast_sub(&n.run_mean)?
            .broadcast_mul(&n.run_inv_std)?;
        let z = self.film.forward(&z, &run)?;
        let logit = self
            .head2
            .forward(&self.head1.forward(&z)?.gelu_erf()?)?
            .squeeze(1)?;
        let embedding = self.embed.forward(&z)?;
        Ok((logit, embedding))
    }
}

/// Number of trained parameters.
pub fn parameter_count(varmap: &candle_nn::VarMap) -> usize {
    varmap.all_vars().iter().map(|v| v.elem_count()).sum()
}

/// CUDA device 0 if built with CUDA and available, else CPU.
pub fn device() -> Device {
    Device::cuda_if_available(0).unwrap_or(Device::Cpu)
}

pub const DTYPE: DType = DType::F32;
