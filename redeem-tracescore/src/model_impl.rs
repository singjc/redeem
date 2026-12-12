//! Signal-shape trace model and data utilities.
//!
//! The public tensors intentionally mirror the OpenDIA ONNX contract.  The reader accepts the
//! existing v1 binary dumps for bring-up and the v2 sidecar layout when present.

use anyhow::{Context, Result, bail};
use candle_core::{Module, Tensor};
use candle_nn::{self as nn, Linear, VarBuilder};
use half::f16;
use memmap2::Mmap;
use rand::{Rng, SeedableRng, seq::SliceRandom};
use rand_chacha::ChaCha8Rng;
use std::{fs::File, path::Path};

pub const FRAGMENTS: usize = 12;
pub const RT_BINS: usize = 32;
pub const IM_BINS: usize = 8;
pub const MS1_CHANNELS: usize = 3;
pub const EMBEDDING: usize = 32;

#[derive(Debug, Clone)]
pub struct TraceExample {
    pub window: u32,
    pub features: Vec<f32>,
    /// The final two v1 fields are the MS1/MS2 scan masks, not labels.
    pub ms1_mask: u32,
    pub ms2_mask: u32,
    pub label: Option<TraceLabel>,
}

#[derive(Debug, Clone, Default)]
pub struct TraceLabel {
    pub decoy: bool,
    pub q_value: f32,
    pub chosen: bool,
    pub score: f32,
    pub network_score: f32,
    pub precursor_id: String,
    pub pair_seed: u64,
}

/// Memory mapped v1 records: u32 window, f32[272], u32 target/decoy.
pub struct V1Dump {
    mmap: Mmap,
    pub records: usize,
}
impl V1Dump {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let file =
            File::open(path.as_ref()).with_context(|| format!("open {:?}", path.as_ref()))?;
        let mmap = unsafe { Mmap::map(&file)? };
        let stride = 4 + (6 * 32 + 6 * 8 + 32 + 12) * 4 + 8;
        if mmap.len() % stride != 0 {
            bail!(
                "v1 dump size {} is not a multiple of record size {stride}",
                mmap.len()
            );
        }
        let records = mmap.len() / stride;
        Ok(Self { mmap, records })
    }
    pub fn get(&self, i: usize) -> Result<TraceExample> {
        let stride = 4 + 272 * 4 + 8;
        let p = i.checked_mul(stride).context("record overflow")?;
        if i >= self.records {
            bail!("record {i} out of range")
        }
        let u32le = |o| u32::from_le_bytes(self.mmap[p + o..p + o + 4].try_into().unwrap());
        let mut features = Vec::with_capacity(272);
        for j in 0..272 {
            let o = p + 4 + j * 4;
            features.push(f32::from_le_bytes(self.mmap[o..o + 4].try_into().unwrap()));
        }
        Ok(TraceExample {
            window: u32le(0),
            features,
            ms1_mask: u32le(4 + 272 * 4),
            ms2_mask: u32le(8 + 272 * 4),
            label: None,
        })
    }
}

/// Load a v2 f16/f32 tensor sidecar. The returned tensor is always f32.
pub fn mmap_tensor(
    path: impl AsRef<Path>,
    shape: &[usize],
    f16_input: bool,
    device: &candle_core::Device,
) -> Result<Tensor> {
    let file = File::open(path.as_ref())?;
    let mmap = unsafe { Mmap::map(&file)? };
    let n: usize = shape.iter().product();
    let expected = n * if f16_input { 2 } else { 4 };
    if mmap.len() != expected {
        bail!(
            "tensor {:?}: {} bytes, expected {expected}",
            path.as_ref(),
            mmap.len()
        );
    }
    let values = (0..n)
        .map(|i| {
            if f16_input {
                f16::from_le_bytes([mmap[2 * i], mmap[2 * i + 1]]).to_f32()
            } else {
                f32::from_le_bytes(mmap[4 * i..4 * i + 4].try_into().unwrap())
            }
        })
        .collect();
    Ok(Tensor::from_vec(values, shape, device)?)
}

#[derive(Debug, Clone, Copy)]
pub struct Augment {
    pub thinning: f32,
    pub noise: f32,
    pub rt_shift: i32,
    pub rt_stretch: f32,
    pub fragment_dropout: f32,
    pub im_blur: f32,
}
pub fn augment(features: &mut [f32], cfg: Augment, rng: &mut ChaCha8Rng) {
    for x in features.iter_mut() {
        if cfg.thinning < 1.0 {
            let keep: f32 = rng.r#gen();
            if keep > cfg.thinning {
                *x = 0.0;
            } else {
                *x *= cfg.thinning;
            }
        }
        *x += rng.gen_range(-cfg.noise..=cfg.noise);
    }
    if cfg.fragment_dropout > 0.0 {
        for frag in 0..FRAGMENTS {
            if rng.r#gen::<f32>() < cfg.fragment_dropout {
                let end = frag * 32;
                for x in &mut features[end..end + 32] {
                    *x = 0.0;
                }
            }
        }
    }
}
pub fn balanced_indices(labels: &[TraceExample], per_class: usize, seed: u64) -> Vec<usize> {
    let mut pos = Vec::new();
    let mut neg = Vec::new();
    for (i, x) in labels.iter().enumerate() {
        if x.label.as_ref().map(is_positive).unwrap_or(false) {
            pos.push(i)
        } else if x.label.as_ref().map(|l| l.decoy).unwrap_or(false) {
            neg.push(i)
        }
    }
    let mut r = ChaCha8Rng::seed_from_u64(seed);
    pos.shuffle(&mut r);
    neg.shuffle(&mut r);
    pos.truncate(per_class);
    neg.truncate(per_class);
    pos.extend(neg);
    pos
}

#[derive(Debug, Clone)]
pub struct TraceBatch {
    pub frag: Tensor,
    pub ms1: Tensor,
    pub fmeta: Tensor,
    pub scalars: Tensor,
    pub run: Tensor,
}
#[derive(Clone)]
pub struct TraceModel {
    frag_conv: nn::Conv1d,
    frag_proj: Linear,
    meta: Linear,
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,
    q2: Linear,
    k2: Linear,
    v2: Linear,
    out2: Linear,
    ff1a: Linear,
    ff2a: Linear,
    ff1b: Linear,
    ff2b: Linear,
    ms1: Linear,
    context: Linear,
    film: Linear,
    head: Linear,
    embed: Linear,
}

/// Number of trainable scalar parameters for the current architecture.
pub fn parameter_count(run_dim: usize, scalar_dim: usize) -> usize {
    let d = 128usize;
    let linear = |input: usize, output: usize| input * output + output;
    // Conv1d weights/bias, fragment projection, metadata projection, Q/K/V/O, two branch MLPs,
    // FiLM, and the two output heads. This is intentionally explicit for audit/report output.
    32 * 8 * 3
        + 32
        + linear(32 * RT_BINS, d)
        + linear(5, d)
        + 8 * linear(d, d)
        + 4 * (linear(d, 1024) + linear(1024, d))
        + linear(MS1_CHANNELS * RT_BINS, 64)
        + linear(scalar_dim, 64)
        + linear(run_dim, 2 * (d + 64 + 64))
        + linear(d + 64 + 64, 1)
        + linear(d + 64 + 64, EMBEDDING)
}
impl TraceModel {
    pub fn new(vb: VarBuilder, run_dim: usize, scalar_dim: usize) -> candle_core::Result<Self> {
        let d = 128;
        Ok(Self {
            frag_conv: nn::conv1d(
                IM_BINS,
                32,
                3,
                nn::Conv1dConfig {
                    padding: 1,
                    ..Default::default()
                },
                vb.pp("frag_conv"),
            )?,
            frag_proj: nn::linear(32 * RT_BINS, d, vb.pp("frag_proj"))?,
            meta: nn::linear(5, d, vb.pp("meta"))?,
            q: nn::linear(d, d, vb.pp("q"))?,
            k: nn::linear(d, d, vb.pp("k"))?,
            v: nn::linear(d, d, vb.pp("v"))?,
            out: nn::linear(d, d, vb.pp("out"))?,
            q2: nn::linear(d, d, vb.pp("q2"))?,
            k2: nn::linear(d, d, vb.pp("k2"))?,
            v2: nn::linear(d, d, vb.pp("v2"))?,
            out2: nn::linear(d, d, vb.pp("out2"))?,
            ff1a: nn::linear(d, 1024, vb.pp("ff1a"))?,
            ff2a: nn::linear(1024, d, vb.pp("ff2a"))?,
            ff1b: nn::linear(d, 1024, vb.pp("ff1b"))?,
            ff2b: nn::linear(1024, d, vb.pp("ff2b"))?,
            ms1: nn::linear(MS1_CHANNELS * RT_BINS, 64, vb.pp("ms1"))?,
            context: nn::linear(scalar_dim, 64, vb.pp("context"))?,
            film: nn::linear(run_dim, 512, vb.pp("film"))?,
            head: nn::linear(d + 64 + 64, 1, vb.pp("head"))?,
            embed: nn::linear(d + 64 + 64, EMBEDDING, vb.pp("embed"))?,
        })
    }
    pub fn forward(&self, b: &TraceBatch) -> candle_core::Result<(Tensor, Tensor)> {
        let (bs, n, _, _) = b.frag.dims4()?;
        let x = b.frag.reshape((bs * n, IM_BINS, RT_BINS))?;
        let x = self
            .frag_conv
            .forward(&x)?
            .gelu()?
            .flatten_from(1)?
            .apply(&self.frag_proj)?
            .reshape((bs, n, 64))?;
        let x = (x + b.fmeta.apply(&self.meta)?)?;
        let q = x.apply(&self.q)?;
        let k = x.apply(&self.k)?.transpose(1, 2)?;
        let v = x.apply(&self.v)?;
        let mut scores = q
            .matmul(&k)?
            .broadcast_div(&Tensor::new(8f32, b.frag.device())?)?;
        // fmeta[..., 0] is the library intensity.  Add it to every query's key
        // score so low-library fragments do not dominate the fragment set.
        // Empty slots carry zero metadata and therefore receive no positive bias.
        let library_bias = b.fmeta.narrow(2, 0, 1)?.squeeze(2)?.unsqueeze(1)?;
        scores = scores.broadcast_add(&library_bias)?;
        let a = nn::ops::softmax(&scores, 2)?;
        let h = a.matmul(&v)?.apply(&self.out)?;
        let h = (h.clone() + h.apply(&self.ff1a)?.gelu()?.apply(&self.ff2a)?)?;
        let q = h.apply(&self.q2)?;
        let k = h.apply(&self.k2)?.transpose(1, 2)?;
        let v = h.apply(&self.v2)?;
        let mut scores = q
            .matmul(&k)?
            .broadcast_div(&Tensor::new(8f32, b.frag.device())?)?;
        let library_bias = b.fmeta.narrow(2, 0, 1)?.squeeze(2)?.unsqueeze(1)?;
        scores = scores.broadcast_add(&library_bias)?;
        let a = nn::ops::softmax(&scores, 2)?;
        let h = a.matmul(&v)?.apply(&self.out2)?;
        let h = (h.clone() + h.apply(&self.ff1b)?.gelu()?.apply(&self.ff2b)?)?.mean(1)?;
        let ms = b.ms1.flatten_from(1)?.apply(&self.ms1)?.gelu()?;
        let ctx = b.scalars.apply(&self.context)?.gelu()?;
        let z = Tensor::cat(&[h, ms, ctx], 1)?;
        let film = b.run.apply(&self.film)?;
        let parts = film.chunk(2, 1)?;
        let gamma = &parts[0];
        let beta = &parts[1];
        let z = z.broadcast_mul(gamma)?.broadcast_add(beta)?;
        Ok((z.apply(&self.head)?.squeeze(1)?, z.apply(&self.embed)?))
    }
}
pub fn ranking_loss(
    logits: &Tensor,
    labels: &Tensor,
    pair_target: &Tensor,
    pair_decoy: &Tensor,
    chosen: &Tensor,
    wrong: &Tensor,
) -> candle_core::Result<Tensor> {
    let probs = candle_nn::ops::sigmoid(logits)?;
    let one = labels.ones_like()?;
    let eps = Tensor::new(1e-6f32, logits.device())?;
    let a = (labels * (probs.clone() + &eps)?.log()?)?;
    let b = ((one.clone() - labels) * ((one.clone() - probs) + &eps)?.log()?)?;
    let bce = (a + b)?.neg()?.mean_all()?;
    let margin = Tensor::new(1f32, logits.device())?;
    let own = (margin.clone() - (pair_target - pair_decoy)?)?
        .relu()?
        .mean_all()?;
    let peak = (margin - (chosen - wrong)?)?.relu()?.mean_all()?;
    let total = (bce + own * 0.25)?;
    Ok((total + peak * 0.25)?)
}
pub fn load_v1(path: impl AsRef<Path>) -> Result<Vec<TraceExample>> {
    let d = V1Dump::open(path)?;
    (0..d.records).map(|i| d.get(i)).collect()
}

/// Join v1 records to the matching labels.tsv by the `window` index.  The dump and labels are
/// intentionally separate because the masks are acquisition metadata, while decoy/chosen/q are
/// scorer labels and must never be inferred from the binary record.
pub fn join_labels(
    mut examples: Vec<TraceExample>,
    labels_path: impl AsRef<Path>,
) -> Result<Vec<TraceExample>> {
    let mut reader = csv::ReaderBuilder::new()
        .delimiter(b'\t')
        .from_path(labels_path)?;
    let headers = reader.headers()?.clone();
    let col = |name: &str| {
        headers
            .iter()
            .position(|x| x == name)
            .with_context(|| format!("missing labels.tsv column {name}"))
    };
    let window = col("window")?;
    let decoy = col("decoy")?;
    let q_value = col("q_value")?;
    let chosen = col("chosen")?;
    let score = col("score")?;
    let network_score = col("network_score")?;
    let precursor = col("precursor_id")?;
    let pair_seed = col("pair_seed")?;
    let mut by_window = std::collections::HashMap::new();
    for row in reader.records() {
        let row = row?;
        let parse = |i: usize| row.get(i).unwrap_or("");
        let w: u32 = parse(window).parse()?;
        by_window.insert(
            w,
            TraceLabel {
                decoy: parse(decoy).parse::<u8>()? != 0,
                q_value: parse(q_value).parse()?,
                chosen: parse(chosen).parse::<u8>()? != 0,
                score: parse(score).parse()?,
                network_score: parse(network_score).parse()?,
                precursor_id: parse(precursor).to_owned(),
                pair_seed: parse(pair_seed).parse().unwrap_or(0),
            },
        );
    }
    for ex in &mut examples {
        ex.label = by_window.remove(&ex.window);
    }
    Ok(examples)
}

pub fn is_positive(label: &TraceLabel) -> bool {
    !label.decoy && label.chosen && label.q_value <= 0.01
}
