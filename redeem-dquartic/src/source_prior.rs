//! Design 3 (DESIGN "Diffusion v3"): a per-precursor source prior that never sees the window.
//!
//! The denoiser models one candidate's clean fragment stack `x_k` `[N, T]` (on the window's
//! track grid, `w * share` as in design 2) from its own noisy stack, its own MS1 isotope trace,
//! m/z, charge and position, and the track m/z values. It never sees the window intensities:
//! the window enters only through the mixture projection at every sampler step, which splits
//! the observation among the candidates in proportion to their prior estimates (plus an
//! "unexplained" share). One step is therefore only an MS1-trace apportionment; combining the
//! prior with the observation needs the iteration.
//!
//! Each candidate is denoised independently (pooling only over its own tracks), so the model is
//! candidate-order equivariant and learns how one precursor's fragments look, not peptides.

use candle_core::{DType, Result, Tensor, D};
use candle_nn::{linear, Linear, Module, VarBuilder};
use redeem_nn::layers::LayerNorm;

use crate::joint::{candidate_xic, clean_sources, karras, source_weight, JointBatch, JointConfig, JointOut, CAND_F};
use crate::model::{layer_norm, Mlp};

/// Typical scale of a clean source value (EDM preconditioning).
const SIGMA_DATA: f64 = 0.25;
/// EDM training noise distribution: ln sigma ~ N(P_MEAN, P_STD^2), clamped to the schedule.
const P_MEAN: f32 = -1.2;
const P_STD: f32 = 1.2;

pub(crate) struct SourcePrior {
    track_in: Mlp,
    ctx_in: Mlp,
    mix: Vec<(LayerNorm, Mlp)>,
    ln_out: LayerNorm,
    out: Linear,
    sigma_min: f32,
    sigma_max: f32,
    eta: f32,
    beta: f32,
}

/// Applies `f` to `x` flattened to `[rows, last]` (contiguous, as CUDA matmul needs).
fn rows(x: &Tensor, f: impl Fn(&Tensor) -> Result<Tensor>) -> Result<Tensor> {
    let mut dims = x.dims().to_vec();
    let last = dims.pop().expect("rank >= 1");
    let y = f(&x.reshape((dims.iter().product::<usize>(), last))?.contiguous()?)?;
    dims.push(y.dim(1)?);
    y.reshape(dims)
}

fn unit_last(x: &Tensor) -> Result<Tensor> {
    x.broadcast_div(&(x.sqr()?.sum_keepdim(D::Minus1)?.sqrt()? + 1e-6)?)
}

impl SourcePrior {
    pub(crate) fn new(cfg: &JointConfig, vb: VarBuilder) -> Result<Self> {
        let t = cfg.scans;
        let d = if cfg.prior_dim > 0 { cfg.prior_dim } else { cfg.dim };
        let layers = if cfg.prior_layers > 0 { cfg.prior_layers } else { cfg.layers };
        Ok(Self {
            track_in: Mlp::new(t + 4, d, d, vb.pp("track_in"))?,
            ctx_in: Mlp::new(t + CAND_F + 2, d, d, vb.pp("ctx_in"))?,
            mix: (0..layers.max(1))
                .map(|i| Ok((layer_norm(d, vb.pp(format!("mix{i}.ln")))?, Mlp::new(2 * d, 2 * d, d, vb.pp(format!("mix{i}.mlp")))?)))
                .collect::<Result<_>>()?,
            ln_out: layer_norm(d, vb.pp("ln_out"))?,
            out: linear(d, t, vb.pp("out"))?,
            sigma_min: cfg.sigma_min,
            sigma_max: cfg.sigma_max,
            eta: cfg.eta,
            beta: cfg.prior_beta,
        })
    }

    /// Track mask `[B, 1, N, 1]` times candidate mask `[B, K, 1, 1]`.
    fn mask(b: &JointBatch) -> Result<Tensor> {
        let (bs, n) = b.ms2_mask.dims2()?;
        let k = b.cand_mask.dim(1)?;
        b.ms2_mask.reshape((bs, 1, n, 1))?.broadcast_mul(&b.cand_mask.reshape((bs, k, 1, 1))?)
    }

    /// Clean per-candidate stacks `[B, K, N, T]` (`w * share`, absent candidates 0).
    fn clean(b: &JointBatch) -> Result<Tensor> {
        let k = b.cand_mask.dim(1)?;
        let s = clean_sources(b)?.narrow(3, 0, k)?.permute((0, 3, 1, 2))?.contiguous()?;
        s.broadcast_mul(&source_weight(b)?.unsqueeze(1)?)
    }

    /// EDM denoiser `D(x, sigma)` for every candidate; `x` `[B, K, N, T]`, `sigma` `[B]`.
    pub(crate) fn denoise(&self, b: &JointBatch, x: &Tensor, sigma: &Tensor) -> Result<Tensor> {
        let (bs, k, n, _) = x.dims4()?;
        let s4 = sigma.reshape((bs, 1, 1, 1))?;
        let var = (s4.sqr()? + SIGMA_DATA * SIGMA_DATA)?;
        let c_in = var.sqrt()?.recip()?;
        let c_skip = (var.recip()? * (SIGMA_DATA * SIGMA_DATA))?;
        let c_out = (s4.broadcast_mul(&var.sqrt()?.recip()?)? * SIGMA_DATA)?;
        let lvl = (sigma.log()? / 4.0)?;
        let (xic, n_iso) = candidate_xic(b)?; // [B, K, T], [B, K]
        let cos = unit_last(x)?.broadcast_mul(&unit_last(&xic)?.unsqueeze(2)?)?.sum_keepdim(3)?;
        let shape = (bs, k, n, 1);
        let mz = b.ms2_mz.reshape((bs, 1, n, 1))?.broadcast_as(shape)?.contiguous()?;
        let ratio = (mz.broadcast_div(&b.cand_mz.reshape((bs, k, 1, 1))?)? / 4.0)?.clamp(0f32, 1f32)?;
        let feats = Tensor::cat(
            &[x.broadcast_mul(&c_in)?, cos, (mz / 1000.0)?, ratio, lvl.reshape((bs, 1, 1, 1))?.broadcast_as(shape)?.contiguous()?],
            3,
        )?;
        let mut h = rows(&feats, |z| self.track_in.forward(z))?; // [B, K, N, d]
        let ctx = Tensor::cat(&[xic, b.cand.clone(), (n_iso.unsqueeze(2)? / 4.0)?, lvl.reshape((bs, 1, 1))?.broadcast_as((bs, k, 1))?.contiguous()?], 2)?;
        h = h.broadcast_add(&rows(&ctx, |z| self.ctx_in.forward(z))?.unsqueeze(2)?)?;
        let m = b.ms2_mask.reshape((bs, 1, n, 1))?;
        let count = (m.sum_keepdim(2)? + 1e-6)?;
        for (ln, mlp) in &self.mix {
            let pooled = h.broadcast_mul(&m)?.sum_keepdim(2)?.broadcast_div(&count)?;
            let z = Tensor::cat(&[rows(&h, |z| ln.forward(z))?, pooled.broadcast_as(h.shape())?.contiguous()?], 3)?;
            h = (&h + rows(&z, |z| mlp.forward(z))?)?;
        }
        let f = rows(&rows(&h, |z| self.ln_out.forward(z))?, |z| self.out.forward(z))?;
        (x.broadcast_mul(&c_skip)? + f.broadcast_mul(&c_out)?)?.broadcast_mul(&Self::mask(b)?)
    }

    /// Mixture projection of prior estimates `[B, K, N, T]` onto the observation: shares are the
    /// estimates' ratios, with `beta * w` for "unexplained". Returns the shares as a [`JointOut`]
    /// and the projected stacks `w * share` `[B, K, N, T]`.
    pub(crate) fn project(&self, b: &JointBatch, est: &Tensor) -> Result<(JointOut, Tensor)> {
        let (bs, k, _, _) = est.dims4()?;
        let w = source_weight(b)?; // [B, N, T]
        let r = est.relu()?.broadcast_mul(&b.cand_mask.reshape((bs, k, 1, 1))?)?.permute((0, 2, 3, 1))?.contiguous()?;
        let un = ((&w * self.beta as f64)? + 1e-4)?.unsqueeze(3)?;
        let all = Tensor::cat(&[r, un], 3)?;
        let shares = all.broadcast_div(&all.sum_keepdim(3)?)?; // [B, N, T, K + 1]
        let sk = shares.narrow(3, 0, k)?.permute((0, 3, 1, 2))?.contiguous()?;
        let x0 = sk.broadcast_mul(&w.unsqueeze(1)?)?;
        let tw = (w.sum(2)?.sum(1)? + 1e-6)?.reshape((bs, 1))?;
        let frac = x0.sum(3)?.sum(2)?.broadcast_div(&tw)?.clamp(1e-6f32, 1f32 - 1e-6)?;
        let presence = (frac.log()? - frac.affine(-1.0, 1.0)?.log()?)?;
        Ok((JointOut { log_shares: shares.clamp(1e-30f32, 1f32)?.log()?, presence }, x0))
    }

    /// Denoise then project (teacher and one-shot paths, and the equivariance test).
    pub(crate) fn denoise_project(&self, b: &JointBatch, x: &Tensor, sigma: &Tensor) -> Result<JointOut> {
        Ok(self.project(b, &self.denoise(b, x, sigma)?)?.0)
    }

    /// One-shot: no state (x = 0 at sigma_max), i.e. the prior means projected.
    pub(crate) fn one_shot(&self, b: &JointBatch) -> Result<JointOut> {
        let (bs, n, t) = b.ms2.dims3()?;
        let x = Tensor::zeros((bs, b.cand_mask.dim(1)?, n, t), DType::F32, b.ms2.device())?;
        self.denoise_project(b, &x, &Tensor::full(self.sigma_max, (bs,), b.ms2.device())?)
    }

    /// Teacher diagnostic: true stacks noised at `sigma`, denoised and projected.
    pub(crate) fn teacher(&self, b: &JointBatch, sigma: f32) -> Result<JointOut> {
        let bs = b.ms2.dim(0)?;
        let x0 = Self::clean(b)?;
        let x = ((&x0 + (x0.randn_like(0.0, 1.0)? * sigma as f64)?)?).broadcast_mul(&Self::mask(b)?)?;
        self.denoise_project(b, &x, &Tensor::full(sigma, (bs,), b.ms2.device())?)
    }

    /// EDM loss `lambda(sigma) |D(x0 + sigma eps) - x0|^2` over real tracks and candidates.
    pub(crate) fn loss(&self, b: &JointBatch) -> Result<Tensor> {
        let bs = b.ms2.dim(0)?;
        let dev = b.ms2.device();
        // Half EDM log-normal, half log-uniform over [sigma_min, sigma_max]: the Karras schedule
        // spends its first steps at high sigma, where the log-normal alone has ~1% of its mass.
        let edm = Tensor::randn(P_MEAN, P_STD, (bs,), dev)?.exp()?;
        let (lo, hi) = (self.sigma_min.ln(), self.sigma_max.ln());
        let uni = Tensor::rand(lo, hi, (bs,), dev)?.exp()?;
        let pick = Tensor::rand(0f32, 1f32, (bs,), dev)?.lt(0.5f64)?;
        let sigma = pick.where_cond(&edm, &uni)?.clamp(self.sigma_min, self.sigma_max)?;
        let x0 = Self::clean(b)?;
        let m = Self::mask(b)?;
        let x = (&x0 + x0.randn_like(0.0, 1.0)?.broadcast_mul(&sigma.reshape((bs, 1, 1, 1))?)?)?.broadcast_mul(&m)?;
        let d = self.denoise(b, &x, &sigma)?;
        let s2 = sigma.sqr()?;
        let weight = ((&s2 + SIGMA_DATA * SIGMA_DATA)? / (s2 * (SIGMA_DATA * SIGMA_DATA))?)?.reshape((bs, 1, 1, 1))?;
        let t = x0.dim(3)? as f64;
        let n = (m.sum_all()?.to_scalar::<f32>()? as f64 * t).max(1.0);
        ((d - x0)?.sqr()?.broadcast_mul(&weight)?.broadcast_mul(&m)?.sum_all()? / n)
    }

    /// `chains` independent chains of `steps` denoiser calls on the Karras schedule, projecting
    /// onto the observation at every step (DDIM at eta 0, ancestral at eta 1).
    pub(crate) fn sample(&self, b: &JointBatch, steps: usize, chains: usize, seed: u64) -> Result<Vec<JointOut>> {
        let (bs, n, t) = b.ms2.dims3()?;
        let k = b.cand_mask.dim(1)?;
        let dev = b.ms2.device();
        if dev.is_cuda() { dev.set_seed(seed)?; }
        let sigmas = karras(self.sigma_min, self.sigma_max, steps.max(1));
        let m = Self::mask(b)?;
        let shape = (bs, k, n, t);
        let mut outs = Vec::new();
        for _ in 0..chains.max(1) {
            let mut x = (Tensor::randn(0f32, 1f32, shape, dev)? * sigmas[0] as f64)?.broadcast_mul(&m)?;
            let mut last = None;
            for (i, &sg) in sigmas.iter().enumerate() {
                let est = self.denoise(b, &x, &Tensor::full(sg, (bs,), dev)?)?.detach();
                let (out, x0) = self.project(b, &est)?;
                if let Some(&next) = sigmas.get(i + 1) {
                    let eps = ((&x - &x0)? / sg as f64)?;
                    let up = self.eta * next * (1.0 - (next / sg).powi(2)).max(0.0).sqrt();
                    let down = (next * next - up * up).max(0.0).sqrt();
                    x = (&x0 + (eps * down as f64)?)?;
                    if up > 0.0 {
                        x = (&x + (Tensor::randn(0f32, 1f32, shape, dev)? * up as f64)?)?;
                    }
                    x = x.broadcast_mul(&m)?.detach();
                }
                last = Some(JointOut { log_shares: out.log_shares.detach(), presence: out.presence.detach() });
            }
            outs.push(last.expect("at least one step"));
        }
        Ok(outs)
    }
}
