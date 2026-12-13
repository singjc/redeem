//! Track-set transformer that predicts, for every MS2 (track, cycle), the share of signal that
//! belongs to the query precursor.
//!
//! Tokens: one per MS2 track and one per MS1 track (features: ln intensity profile, relative
//! profile, its product and cosine with the precursor isotope XIC, m/z; MS1 also its isotope
//! offset), plus one precursor token carrying the XIC.
//! Each block lets the context (precursor + MS1) attend to itself and to the MS2 tracks, then
//! the MS2 tracks attend to the context. Attention cost is O(M^2 + N*M), never O(N^2).
//! MS2<->MS1 attention logits get a learned per-head bonus for elution-profile cosine, and each
//! MS2 track sees its best elution match inside vs outside the own isolation window. The
//! logits start from that elution-match baseline (a learned multiple of the margin) and the
//! network learns the correction.
//! The head emits T logits per MS2 track.
//!
//! Diffusion mode (`diffusion_steps > 0`): the same network denoises each track's share (its
//! intensity-weighted mean over cycles). x0 = 2 y - 1 in [-1, 1]; training draws t ~ U(0, 1) and
//! feeds x_t = sqrt(a_t) x0 + sqrt(1 - a_t) eps (cosine schedule) per track plus a time
//! embedding; the head still predicts per-cycle logits, trained with the same loss. Inference
//! runs deterministic DDIM from noise. The
//! noise and time inputs are zero-initialised, so a diffusion model initialised from a
//! deterministic checkpoint starts out identical to it.

use candle_core::{DType, Module, Result, Tensor, D};
use candle_nn::{init::Init, linear, ops::softmax, Linear, VarBuilder};
use redeem_properties::foundation::layers::FoundationLayerNorm as LayerNorm;
use serde::{Deserialize, Serialize};

use crate::batch::{Batch, ISOTOPE_DA, ISOTOPE_PPM};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelConfig {
    /// Cycles per window (T).
    pub scans: usize,
    pub dim: usize,
    pub layers: usize,
    pub heads: usize,
    /// 0: deterministic. N: diffusion over the shares, N DDIM steps at inference.
    #[serde(default)]
    pub diffusion_steps: usize,
}

/// Linear layer initialised to zero (its output starts at 0).
fn zero_linear(i: usize, o: usize, vb: VarBuilder) -> Result<Linear> {
    Ok(Linear::new(vb.get_with_hints((o, i), "weight", Init::Const(0.0))?, Some(vb.get_with_hints(o, "bias", Init::Const(0.0))?)))
}

/// Cosine schedule: signal fraction a(t) for t in [0, 1].
fn alpha_bar(t: f64) -> f64 {
    ((t + 0.008) / 1.008 * std::f64::consts::FRAC_PI_2).cos().powi(2).clamp(1e-5, 0.9999)
}

/// Intensity-weighted mean over cycles `[B, N, 1]` of per-cycle shares `[B, N, T]`: the
/// diffused variable. Diffusing per (track, cycle) leaks the answer: a track's share is nearly
/// constant over cycles, so averaging its T noisy copies cancels the noise (sampling got worse
/// with every DDIM step).
fn track_share(share: &Tensor, b: &Batch) -> Result<Tensor> {
    let lin = (b.ms2.exp()? - 1.0)?.relu()?;
    (share * &lin)?.sum_keepdim(2)?.broadcast_div(&(lin.sum_keepdim(2)? + 1e-6)?)
}

/// Sinusoidal embedding `[B, 16]` of times `t` `[B]` in [0, 1].
fn time_embedding(t: &Tensor) -> Result<Tensor> {
    let f: Vec<f32> = (0..8).map(|k| 1000.0 * (-(10_000f32.ln()) * k as f32 / 8.0).exp()).collect();
    let arg = t.unsqueeze(1)?.broadcast_mul(&Tensor::new(f.as_slice(), t.device())?.unsqueeze(0)?)?;
    Tensor::cat(&[arg.sin()?, arg.cos()?], 1)
}

/// candle-nn's fused `LayerNorm` passes no gradient (forward-only op in candle 0.8), which
/// silently froze everything below every norm; the foundation model's version is differentiable.
fn layer_norm(d: usize, vb: VarBuilder) -> Result<LayerNorm> {
    LayerNorm::new(d, 1e-5, vb)
}

struct Mlp(Linear, Linear);

impl Mlp {
    fn new(i: usize, h: usize, o: usize, vb: VarBuilder) -> Result<Self> {
        Ok(Self(linear(i, h, vb.pp("a"))?, linear(h, o, vb.pp("b"))?))
    }
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.1.forward(&self.0.forward(x)?.gelu()?)
    }
}

struct Attention {
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    heads: usize,
    /// `[1, H, 1, 1]` per-head weight of the elution-similarity attention bias.
    elution: Tensor,
}

impl Attention {
    fn new(d: usize, heads: usize, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            q: linear(d, d, vb.pp("q"))?,
            k: linear(d, d, vb.pp("k"))?,
            v: linear(d, d, vb.pp("v"))?,
            o: linear(d, d, vb.pp("o"))?,
            heads,
            elution: vb.get_with_hints((1, heads, 1, 1), "elution", Init::Const(4.0))?,
        })
    }

    /// `x` `[B, N, D]` attends to `ctx` `[B, M, D]`; `mask` `[B, M]` is 1 for real tokens.
    /// `sim` `[B, N, M]` (elution-profile cosine) is added to the logits, weighted per head.
    fn forward(&self, x: &Tensor, ctx: &Tensor, mask: &Tensor, sim: Option<&Tensor>) -> Result<Tensor> {
        let (b, n, d) = x.dims3()?;
        let m = ctx.dim(1)?;
        let (h, dh) = (self.heads, d / self.heads);
        let split = |t: Tensor, len: usize| t.reshape((b, len, h, dh))?.transpose(1, 2)?.contiguous();
        let q = split(self.q.forward(x)?, n)?;
        let k = split(self.k.forward(ctx)?, m)?;
        let v = split(self.v.forward(ctx)?, m)?;
        let mut att = (q.matmul(&k.t()?.contiguous()?)? / (dh as f64).sqrt())?;
        if let Some(sim) = sim {
            att = att.broadcast_add(&sim.unsqueeze(1)?.broadcast_mul(&self.elution)?)?;
        }
        let bias = ((mask - 1.0)? * 1e9)?.reshape((b, 1, 1, m))?;
        let att = softmax(&att.broadcast_add(&bias)?, D::Minus1)?;
        let y = att.matmul(&v)?.transpose(1, 2)?.reshape((b, n, d))?;
        self.o.forward(&y)
    }
}

struct Block {
    ln: Vec<LayerNorm>,
    ctx_self: Attention,
    ctx_from_ms2: Attention,
    ms2_from_ctx: Attention,
    ff_ms2: Mlp,
    ff_ctx: Mlp,
}

impl Block {
    fn new(d: usize, heads: usize, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            ln: (0..7).map(|i| layer_norm(d, vb.pp(format!("ln{i}")))).collect::<Result<_>>()?,
            ctx_self: Attention::new(d, heads, vb.pp("ctx_self"))?,
            ctx_from_ms2: Attention::new(d, heads, vb.pp("ctx_from_ms2"))?,
            ms2_from_ctx: Attention::new(d, heads, vb.pp("ms2_from_ctx"))?,
            ff_ms2: Mlp::new(d, 4 * d, d, vb.pp("ff_ms2"))?,
            ff_ctx: Mlp::new(d, 4 * d, d, vb.pp("ff_ctx"))?,
        })
    }

    /// `sim` `[B, N, 1 + M]`: elution cosine of each MS2 track to each context token.
    fn forward(&self, h: &Tensor, c: &Tensor, h_mask: &Tensor, c_mask: &Tensor, sim: &Tensor) -> Result<(Tensor, Tensor)> {
        let ln = |i: usize, x: &Tensor| self.ln[i].forward(x);
        let x = ln(0, c)?;
        let c = (c + self.ctx_self.forward(&x, &x, c_mask, None)?)?;
        let sim_t = sim.transpose(1, 2)?.contiguous()?;
        let c = (&c + self.ctx_from_ms2.forward(&ln(1, &c)?, &ln(2, h)?, h_mask, Some(&sim_t))?)?;
        let h = (h + self.ms2_from_ctx.forward(&ln(3, h)?, &ln(4, &c)?, c_mask, Some(sim))?)?;
        let h = (&h + self.ff_ms2.forward(&ln(5, &h)?)?)?;
        let c = (&c + self.ff_ctx.forward(&ln(6, &c)?)?)?;
        Ok((h, c))
    }
}

pub struct DeconvModel {
    ms2_in: Mlp,
    ms1_in: Mlp,
    prec_in: Mlp,
    blocks: Vec<Block>,
    ln_out: LayerNorm,
    head: Linear,
    /// Weight of the elution-match prior added to the logits (see [`DeconvModel::forward`]).
    prior: Tensor,
    /// Weight of the library-match prior (predicted relative intensity of the matched fragment).
    lib_prior: Tensor,
    /// Diffusion inputs: noisy shares `[T] -> D` per track and time embedding `16 -> D`.
    noise: Option<(Linear, Linear, Linear)>,
    steps: usize,
}

/// Per-track features from `[B, N, T]` ln(1 + I): `[ln / 16, I / max_t I]`.
fn profile(x: &Tensor) -> Result<Tensor> {
    Tensor::cat(&[(x / 16.0)?, relative(x)?], D::Minus1)
}

/// `I / max_t I` from ln(1 + I).
fn relative(x: &Tensor) -> Result<Tensor> {
    let lin = (x.exp()? - 1.0)?;
    lin.broadcast_div(&(lin.max_keepdim(D::Minus1)? + 1.0)?)
}

/// Precursor isotope (0..=3, within [`ISOTOPE_PPM`]) weights `[B, M]`.
fn isotope_weights(b: &Batch, iso: &Tensor) -> Result<Tensor> {
    let z = b.precursor.narrow(1, 1, 1)?;
    let off_da = ((iso.round()? - iso)?.abs()? * ISOTOPE_DA)?.broadcast_div(&z)?;
    let near = off_da.lt(&(&b.ms1_mz * (ISOTOPE_PPM * 1e-6))?)?;
    let range = iso.ge(-0.5)?.mul(&iso.le(3.5)?)?;
    near.mul(&range)?.to_dtype(DType::F32)? * &b.ms1_mask
}

/// Summed MS1 XIC `[B, T]` (max 1) of the tracks weighted by `w` `[B, M]`.
fn xic(b: &Batch, w: &Tensor) -> Result<Tensor> {
    let xic = (b.ms1.exp()? - 1.0)?.broadcast_mul(&w.unsqueeze(2)?)?.sum(1)?;
    xic.broadcast_div(&(xic.max_keepdim(D::Minus1)? + 1.0)?)
}

/// Elementwise product and cosine of each track's relative profile `[B, N, T]` with `xic` `[B, T]`.
fn match_xic(rel: &Tensor, xic: &Tensor) -> Result<[Tensor; 2]> {
    let prod = rel.broadcast_mul(&xic.unsqueeze(1)?)?;
    let norm = rel.sqr()?.sum_keepdim(2)?.sqrt()?.broadcast_mul(&xic.sqr()?.sum_keepdim(1)?.sqrt()?.unsqueeze(1)?)?;
    Ok([prod.clone(), prod.sum_keepdim(2)?.broadcast_div(&(norm + 1e-6)?)?])
}

/// Pairwise elution cosine `[B, N, M]` of MS2 to MS1 tracks, and each MS2 track's best match
/// `[B, N, 1]` inside and outside the own isolation window (-1 if there is none).
pub fn elution(b: &Batch) -> Result<(Tensor, Tensor, Tensor)> {
    let unit = |x: &Tensor| -> Result<Tensor> {
        let rel = relative(x)?;
        rel.broadcast_div(&(rel.sqr()?.sum_keepdim(2)?.sqrt()? + 1e-6)?)
    };
    let sim = unit(&b.ms2)?.matmul(&unit(&b.ms1)?.t()?.contiguous()?)?;
    // Tracks outside `w` drop by 2, below any cosine.
    let best = |w: &Tensor| sim.broadcast_add(&((w - 1.0)? * 2.0)?.unsqueeze(1)?)?.max_keepdim(2)?.clamp(-1f32, 1f32);
    let own = best(&b.ms1_own)?;
    let other = best(&(&b.ms1_mask - &b.ms1_own)?)?;
    Ok((sim, own, other))
}

impl DeconvModel {
    pub fn new(cfg: &ModelConfig, vb: VarBuilder) -> Result<Self> {
        let (t, d) = (cfg.scans, cfg.dim);
        Ok(Self {
            ms2_in: Mlp::new(3 * t + 8, d, d, vb.pp("ms2_in"))?,
            ms1_in: Mlp::new(3 * t + 5, d, d, vb.pp("ms1_in"))?,
            prec_in: Mlp::new(2 * t + 4, d, d, vb.pp("prec_in"))?,
            blocks: (0..cfg.layers)
                .map(|i| Block::new(d, cfg.heads, vb.pp(format!("block{i}"))))
                .collect::<Result<_>>()?,
            ln_out: layer_norm(d, vb.pp("ln_out"))?,
            head: linear(d, t, vb.pp("head"))?,
            prior: vb.get_with_hints(1, "prior", Init::Const(10.0))?,
            lib_prior: vb.get_with_hints(1, "lib_prior", Init::Const(2.0))?,
            noise: match cfg.diffusion_steps {
                0 => None,
                _ => Some((
                    zero_linear(1, d, vb.pp("noisy_in"))?,
                    linear(16, d, vb.pp("time_a"))?,
                    zero_linear(d, d, vb.pp("time_b"))?,
                )),
            },
            steps: cfg.diffusion_steps,
        })
    }

    /// Logits `[B, N, T]` of the share of each MS2 value that belongs to the precursor
    /// (diffusion: DDIM sample from noise).
    pub fn forward(&self, b: &Batch) -> Result<Tensor> {
        if self.noise.is_none() {
            return self.denoise(b, None);
        }
        let (n, tracks, _) = b.target.dims3()?;
        let mut x = Tensor::randn(0f32, 1f32, (n, tracks, 1), b.target.device())?;
        let mut logits = None;
        for i in (1..=self.steps).rev() {
            let (t, s) = (i as f64 / self.steps as f64, (i - 1) as f64 / self.steps as f64);
            let tt = Tensor::full(t as f32, n, b.target.device())?;
            // Sampling needs no gradient: detach so the 8 step graphs are not all kept alive.
            let l = self.denoise(b, Some((&x, &tt)))?.detach();
            let x0 = ((track_share(&candle_nn::ops::sigmoid(&l)?, b)? * 2.0)? - 1.0)?;
            let (at, as_) = (alpha_bar(t), alpha_bar(s));
            let eps = ((&x - (&x0 * at.sqrt())?)? / (1.0 - at).sqrt())?;
            x = ((&x0 * as_.sqrt())? + (eps * (1.0 - as_).sqrt())?)?;
            logits = Some(l);
        }
        Ok(logits.expect("diffusion_steps > 0"))
    }

    /// Training logits: deterministic, or (diffusion) x0 predicted from the target noised at
    /// random times.
    pub fn train_logits(&self, b: &Batch) -> Result<Tensor> {
        if self.noise.is_none() {
            return self.denoise(b, None);
        }
        let dev = b.target.device();
        let n = b.target.dim(0)?;
        let t = Tensor::rand(0f32, 1f32, n, dev)?;
        let ab: Vec<f32> = t.to_vec1::<f32>()?.iter().map(|&t| alpha_bar(t as f64) as f32).collect();
        let ab = Tensor::new(ab.as_slice(), dev)?.reshape((n, 1, 1))?;
        let x0 = ((track_share(&b.target, b)? * 2.0)? - 1.0)?;
        let eps = Tensor::randn(0f32, 1f32, x0.shape(), dev)?;
        let xt = (x0.broadcast_mul(&ab.sqrt()?)? + eps.broadcast_mul(&ab.affine(-1.0, 1.0)?.sqrt()?)?)?;
        self.denoise(b, Some((&xt, &t)))
    }

    /// The network; `noisy` is (x_t `[B, N, 1]`, t `[B]`) in diffusion mode.
    fn denoise(&self, b: &Batch, noisy: Option<(&Tensor, &Tensor)>) -> Result<Tensor> {
        let pmz = b.precursor.narrow(1, 0, 1)?;
        let z = b.precursor.narrow(1, 1, 1)?;
        let iso = (b.ms1_mz.broadcast_sub(&pmz)?.broadcast_mul(&z)? / ISOTOPE_DA)?;
        // Reference elution profiles: the precursor's isotopes and everything in its own window.
        let prec_xic = xic(b, &isotope_weights(b, &iso)?)?;
        let own_xic = xic(b, &b.ms1_own)?;
        let matched = |x: &Tensor| -> Result<Tensor> {
            let rel = relative(x)?;
            let [p1, c1] = match_xic(&rel, &prec_xic)?;
            let [_, c2] = match_xic(&rel, &own_xic)?;
            Tensor::cat(&[profile(x)?, p1, c1, c2], 2)
        };
        let (sim, own_best, other_best) = elution(b)?;
        let margin = (&own_best - &other_best)?;
        let ms2 = Tensor::cat(
            &[
                matched(&b.ms2)?,
                own_best,
                other_best,
                margin.clone(),
                b.ms2_lib.unsqueeze(2)?,
                b.ms2_lib.gt(0f32)?.to_dtype(DType::F32)?.unsqueeze(2)?,
                (b.ms2_mz.unsqueeze(2)? / 1000.0)?,
            ],
            2,
        )?;
        let iso = (iso.clamp(-5f32, 10f32)? / 5.0)?;
        let ms1 = Tensor::cat(
            &[matched(&b.ms1)?, iso.unsqueeze(2)?, b.ms1_own.unsqueeze(2)?, (b.ms1_mz.unsqueeze(2)? / 1000.0)?],
            2,
        )?;
        let prec = Tensor::cat(&[(pmz / 1000.0)?, (z / 4.0)?, (&b.width / 24.0)?, prec_xic, own_xic], 1)?.unsqueeze(1)?;

        let mut h = self.ms2_in.forward(&ms2)?;
        if let (Some((noisy_in, time_a, time_b)), Some((xt, t))) = (&self.noise, noisy) {
            let temb = time_b.forward(&time_a.forward(&time_embedding(t)?)?.gelu()?)?.unsqueeze(1)?;
            h = (h + noisy_in.forward(xt)?)?.broadcast_add(&temb)?;
        }
        let mut c = Tensor::cat(&[self.prec_in.forward(&prec)?, self.ms1_in.forward(&ms1)?], 1)?;
        let ones = Tensor::ones((b.ms1_mask.dim(0)?, 1), DType::F32, b.ms1_mask.device())?;
        let c_mask = Tensor::cat(&[&ones, &b.ms1_mask], 1)?;
        let sim = Tensor::cat(&[sim.zeros_like()?.narrow(2, 0, 1)?, sim], 2)?;
        for blk in &self.blocks {
            (h, c) = blk.forward(&h, &c, &b.ms2_mask, &c_mask, &sim)?;
        }
        // The network learns a correction on top of the elution-match baseline:
        // logit = prior * (best own-window match - best other match) + head(h).
        let prior = (margin.broadcast_mul(&self.prior)? + b.ms2_lib.unsqueeze(2)?.broadcast_mul(&self.lib_prior)?)?;
        self.head.forward(&self.ln_out.forward(&h)?)?.broadcast_add(&prior)
    }
}

/// Binary cross-entropy against the target share. Each observed, unpadded MS2 value is
/// weighted by ln(1 + I) (`power` 0) or I^power; weights are normalised per sample, so every
/// precursor counts equally. Higher powers focus on the intense peaks that dominate spectrum
/// similarity.
pub fn loss(logits: &Tensor, b: &Batch, power: f64) -> Result<Tensor> {
    let w = if power == 0.0 { b.ms2.clone() } else { ((b.ms2.exp()? - 1.0)?.relu()? + 1e-6)?.powf(power)? };
    let w = w.broadcast_mul(&b.ms2_mask.unsqueeze(2)?)?;
    let w = w.broadcast_div(&(w.sum_keepdim(2)?.sum_keepdim(1)? + 1e-12)?)?;
    let softplus = (logits.relu()? + (logits.abs()?.neg()?.exp()? + 1.0)?.log()?)?;
    let bce = (softplus - (&b.target * logits)?)?;
    (bce * &w)?.sum_all()? / b.ms2.dim(0)? as f64
}

/// Mean over samples of the cosine between the predicted own spectrum (sum over cycles of
/// I * share) and the target one (sum of I * target). This is the validation metric; as a loss
/// term (1 - cosine) it rewards selecting the right peaks over calibrated but flat shares.
pub fn spectrum_cosine(logits: &Tensor, b: &Batch) -> Result<Tensor> {
    let lin = ((b.ms2.exp()? - 1.0)?.relu()?.broadcast_mul(&b.ms2_mask.unsqueeze(2)?))?;
    let pred = (&lin * candle_nn::ops::sigmoid(logits)?)?.sum(2)?;
    let own = (&lin * &b.target)?.sum(2)?;
    let dot = (&pred * &own)?.sum(1)?;
    let norm = (pred.sqr()?.sum(1)?.sqrt()? * own.sqr()?.sum(1)?.sqrt()?)?;
    (dot / (norm + 1e-6)?)?.mean_all()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::batch::collate;
    use crate::window::{Query, Sample, Tracks};
    use candle_core::Device;
    use candle_nn::{AdamW, Optimizer, ParamsAdamW, VarMap};

    #[test]
    fn learns_a_toy_split() {
        // The MS2 track that co-elutes with the precursor's MS1 has share 1, the other 0.
        // Which m/z carries the precursor varies, so only elution matching solves it.
        let t: usize = 8;
        let peak = |apex: usize| (0..t).map(move |c| if c.abs_diff(apex) <= 1 { 1e5f32 } else { 0.0 });
        let sample = |a: usize, b: usize, swap: bool| {
            let (x, y) = if swap { (b, a) } else { (a, b) };
            Sample {
                query: Query { precursor_id: "x".into(), mz: 500.0, charge: 2, rt: 0.0 },
                lo: 496.0,
                hi: 504.0,
                own_lo: 499.0,
                own_hi: 501.0,
                rt: vec![0.0; t],
                ms1: Tracks { mz: vec![500.0, 502.0], int: peak(a).chain(peak(b)).collect() },
                ms2: Tracks { mz: vec![300.0, 400.0], int: peak(x).chain(peak(y)).collect() },
                ms2_target: (0..2 * t).map(|i| ((i < t) != swap) as u8 as f32).collect(),
                library: Vec::new(),
            }
        };
        let samples: Vec<Sample> = (1..t - 1)
            .flat_map(|a| (1..t - 1).filter(move |b| a.abs_diff(*b) >= 3).map(move |b| (a, b)))
            .enumerate()
            .map(|(i, (a, b))| sample(a, b, i % 2 == 1))
            .collect();
        let b = collate(&samples, 16, 16, &Device::Cpu).unwrap();
        // Deterministic, and diffusion (trained on noised targets, scored on DDIM samples).
        for diffusion_steps in [0, 4] {
            let cfg = ModelConfig { scans: t, dim: 32, layers: 2, heads: 2, diffusion_steps };
            let vm = VarMap::new();
            let model = DeconvModel::new(&cfg, VarBuilder::from_varmap(&vm, DType::F32, &Device::Cpu)).unwrap();
            let mut opt = AdamW::new(vm.all_vars(), ParamsAdamW { lr: 3e-3, ..Default::default() }).unwrap();
            let first = loss(&model.forward(&b).unwrap(), &b, 0.0).unwrap().to_scalar::<f32>().unwrap();
            for _ in 0..300 {
                opt.backward_step(&loss(&model.train_logits(&b).unwrap(), &b, 0.0).unwrap()).unwrap();
            }
            let last = loss(&model.forward(&b).unwrap(), &b, 0.0).unwrap().to_scalar::<f32>().unwrap();
            assert_eq!(model.forward(&b).unwrap().dims(), &[samples.len(), 2, t]);
            assert!(last < 0.25 * first, "diffusion_steps {diffusion_steps}: {first} -> {last}");
        }
        // Every parameter gets a gradient, except where none is expected: key biases (softmax is
        // shift-invariant), ctx_self.elution (no sim there), the last block's context update
        // (nothing reads it), time_a (behind the zero-initialised time_b) and lib_prior (no library).
        let cfg = ModelConfig { scans: t, dim: 32, layers: 2, heads: 2, diffusion_steps: 4 };
        let vm = VarMap::new();
        let model = DeconvModel::new(&cfg, VarBuilder::from_varmap(&vm, DType::F32, &Device::Cpu)).unwrap();
        let grads = loss(&model.train_logits(&b).unwrap(), &b, 0.0).unwrap().backward().unwrap();
        let data = vm.data().lock().unwrap();
        let exempt = ["k.bias", "ctx_self.elution", "block1.ff_ctx", "block1.ln6", "time_a", "lib_prior"];
        let dead: Vec<&String> = data
            .iter()
            .filter(|(name, _)| !exempt.iter().any(|e| name.contains(e)))
            .filter(|(_, v)| grads.get(v.as_tensor()).map_or(true, |g| g.abs().unwrap().sum_all().unwrap().to_scalar::<f32>().unwrap() == 0.0))
            .map(|(name, _)| name)
            .collect();
        assert!(dead.is_empty(), "no gradient: {dead:?}");
    }
}
