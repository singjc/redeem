//! v6 model: library-free signal tower (frozen after training), library head and fusion.

use candle_core::{Module, Result, Tensor};
use candle_nn::{
    conv1d, layer_norm, linear, ops::softmax_last_dim, Conv1d, Conv1dConfig, Init, LayerNorm, Linear, VarBuilder,
};
use serde::{Deserialize, Serialize};

use super::{CH, EMB, K, LIBF, RTF, T, TIM, TM, TOK, TSC, WF};

const LN_EPS: f64 = 1e-5;
/// Scale of the gated sums (a window has at most 15 tokens).
const POOL_SCALE: f64 = 0.25;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Cfg {
    pub d: usize,
    pub heads: usize,
    pub conv: usize,
    pub tc: usize,
    pub layers: usize,
    pub ff: usize,
    /// Width of the library head.
    pub lh: usize,
}

impl Default for Cfg {
    fn default() -> Self {
        Self { d: 96, heads: 4, conv: 48, tc: 64, layers: 3, ff: 192, lh: 32 }
    }
}

/// Token self-attention with a per-head additive bias matrix.
struct Block {
    ln1: LayerNorm,
    qkv: Linear,
    o: Linear,
    ln2: LayerNorm,
    ff1: Linear,
    ff2: Linear,
    heads: usize,
}

impl Block {
    fn new(c: &Cfg, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            ln1: layer_norm(c.d, LN_EPS, vb.pp("ln1"))?,
            qkv: linear(c.d, 3 * c.d, vb.pp("qkv"))?,
            o: linear(c.d, c.d, vb.pp("o"))?,
            ln2: layer_norm(c.d, LN_EPS, vb.pp("ln2"))?,
            ff1: linear(c.d, c.ff, vb.pp("ff1"))?,
            ff2: linear(c.ff, c.d, vb.pp("ff2"))?,
            heads: c.heads,
        })
    }

    /// `x [W,N,d]`, `bias [W,H,N,N]`.
    fn forward(&self, x: &Tensor, bias: &Tensor) -> Result<Tensor> {
        let (w, n, d) = x.dims3()?;
        let dh = d / self.heads;
        let qkv = self.qkv.forward(&self.ln1.forward(x)?)?.reshape((w, n, 3, self.heads, dh))?;
        let part = |i: usize| -> Result<Tensor> { qkv.narrow(2, i, 1)?.squeeze(2)?.transpose(1, 2)?.contiguous() };
        let (q, k, v) = (part(0)?, part(1)?, part(2)?);
        let s = (q.matmul(&k.transpose(2, 3)?.contiguous()?)? * (1.0 / (dh as f64).sqrt()))?;
        let a = softmax_last_dim(&(s + bias)?)?;
        let o = a.matmul(&v)?.transpose(1, 2)?.contiguous()?.reshape((w, n, d))?;
        let x = (x + self.o.forward(&o)?)?;
        let f = self.ff2.forward(&self.ff1.forward(&self.ln2.forward(&x)?)?.gelu_erf()?)?;
        x + f
    }
}

fn mlp(i: usize, h: usize, o: usize, vb: VarBuilder) -> Result<(Linear, Linear)> {
    Ok((linear(i, h, vb.pp("l1"))?, linear(h, o, vb.pp("l2"))?))
}

fn run(m: &(Linear, Linear), x: &Tensor) -> Result<Tensor> {
    m.1.forward(&m.0.forward(x)?.gelu_erf()?)
}

/// Device inputs of one batch (see `data::Enc`).
pub struct Inputs {
    pub tok: Tensor,
    pub flags: Tensor,
    pub im: Tensor,
    pub tsc: Tensor,
    pub coel: Tensor,
    pub present: Tensor,
    pub lib: Tensor,
    pub rtf: Tensor,
    pub wf: Tensor,
}

pub struct TowerOut {
    /// `[W]`
    pub logit: Tensor,
    /// `[W, TOK, d]`
    pub z: Tensor,
    /// `[W, d]` gated-sum pooled embedding.
    pub pooled: Tensor,
    /// `[W * TOK, tc, T]` token-time features (reconstruction head).
    pub tf: Tensor,
}

/// Library-free signal tower.
pub struct Tower {
    pub cfg: Cfg,
    conv1: Conv1d,
    conv2: Conv1d,
    conv3: Conv1d,
    tpool: Linear,
    pos: Tensor,
    tproj: Linear,
    flag_emb: Linear,
    im_emb: Linear,
    tsc_emb: Linear,
    /// Per head: weight and offset of the co-elution bias.
    coel_w: Tensor,
    coel_b: Tensor,
    blocks: Vec<Block>,
    ln: LayerNorm,
    gate: Linear,
    val: Linear,
    head: (Linear, Linear),
    // Self-supervised heads.
    recon: Conv1d,
    swap: Linear,
}

impl Tower {
    pub fn new(cfg: Cfg, vb: VarBuilder) -> Result<Self> {
        let c = &cfg;
        let p = |pad: usize, dil: usize| Conv1dConfig { padding: pad, dilation: dil, ..Default::default() };
        Ok(Self {
            conv1: conv1d(CH, c.conv, 5, p(2, 1), vb.pp("conv1"))?,
            conv2: conv1d(c.conv, c.conv, 5, p(4, 2), vb.pp("conv2"))?,
            conv3: conv1d(c.conv, c.tc, 3, p(1, 1), vb.pp("conv3"))?,
            tpool: linear(c.tc, 1, vb.pp("tpool"))?,
            pos: vb.get_with_hints(T, "pos", Init::Const(0.0))?,
            tproj: linear(2 * c.tc, c.d, vb.pp("tproj"))?,
            flag_emb: linear(TM, c.d, vb.pp("flag_emb"))?,
            im_emb: linear(TIM, c.d, vb.pp("im_emb"))?,
            tsc_emb: linear(TSC, c.d, vb.pp("tsc_emb"))?,
            coel_w: vb.get_with_hints((1, c.heads, 1, 1), "coel_w", Init::Const(2.0))?,
            coel_b: vb.get_with_hints((1, c.heads, 1, 1), "coel_b", Init::Const(0.0))?,
            blocks: (0..c.layers).map(|i| Block::new(c, vb.pp(format!("blk{i}")))).collect::<Result<_>>()?,
            ln: layer_norm(c.d, LN_EPS, vb.pp("ln"))?,
            gate: linear(c.d, 1, vb.pp("gate"))?,
            val: linear(c.d, c.d, vb.pp("val"))?,
            head: mlp(c.d + 1, c.d, 1, vb.pp("head"))?,
            recon: conv1d(c.tc, 1, 1, Default::default(), vb.pp("recon"))?,
            swap: linear(c.d, 1, vb.pp("swap"))?,
            cfg,
        })
    }

    pub fn forward(&self, x: &Inputs) -> Result<TowerOut> {
        let c = &self.cfg;
        let w = x.tok.dim(0)?;
        let t = x.tok.reshape((w * TOK, CH, T))?;
        let t = self.conv1.forward(&t)?.gelu_erf()?;
        let t = self.conv2.forward(&t)?.gelu_erf()?;
        let tf = self.conv3.forward(&t)?.gelu_erf()?;
        let tt = tf.transpose(1, 2)?.contiguous()?; // [W*TOK, T, tc]
        let a = softmax_last_dim(&self.tpool.forward(&tt)?.squeeze(2)?.broadcast_add(&self.pos)?)?.unsqueeze(1)?;
        let pooled_t = a.matmul(&tt)?.squeeze(1)?;
        let centre = tt.narrow(1, T / 2, 1)?.squeeze(1)?.contiguous()?;
        let e = self.tproj.forward(&Tensor::cat(&[&pooled_t, &centre], 1)?)?.reshape((w, TOK, c.d))?;
        let e = (((e + self.flag_emb.forward(&x.flags)?)? + self.im_emb.forward(&x.im)?)? + self.tsc_emb.forward(&x.tsc)?)?;
        // Attention bias: co-elution per head, absent keys masked.
        let coel = x.coel.unsqueeze(1)?; // [W,1,N,N]
        let key_mask = ((x.present.clone() - 1.0)? * 1e4)?.reshape((w, 1, 1, TOK))?;
        let bias = coel.broadcast_mul(&self.coel_w)?.broadcast_add(&self.coel_b)?.broadcast_add(&key_mask)?;
        let mut z = e;
        for b in &self.blocks {
            z = b.forward(&z, &bias)?;
        }
        let z = self.ln.forward(&z)?;
        // Gated sum over present tokens: evidence adds up.
        let pm = x.present.unsqueeze(2)?; // [W,N,1]
        let g = (candle_nn::ops::sigmoid(&self.gate.forward(&z)?)? * &pm)?;
        let pooled = (self.val.forward(&z)?.broadcast_mul(&g)?.sum(1)? * POOL_SCALE)?;
        let count = (g.sum(1)? * POOL_SCALE)?; // [W,1]
        let logit = run(&self.head, &Tensor::cat(&[&pooled, &count], 1)?)?.squeeze(1)?;
        Ok(TowerOut { logit, z, pooled, tf })
    }

    /// Self-supervised losses: masked-slot reconstruction (MSE) and swapped-trace detection (BCE over present fragments).
    pub fn ssl(&self, o: &TowerOut, recon: &Tensor, mask: &Tensor, swapped: &Tensor, present_frag: &Tensor) -> Result<(Tensor, Tensor)> {
        let c = &self.cfg;
        let w = recon.dim(0)?;
        let frag_tf = o.tf.reshape((w, TOK, c.tc, T))?.narrow(1, 0, K)?.contiguous()?.reshape((w * K, c.tc, T))?;
        let pred = self.recon.forward(&frag_tf)?.reshape((w, K, T))?;
        let se = ((pred - recon)?.sqr()? * mask)?.sum_all()?;
        let l_recon = (se / (mask.sum_all()? + 1.0)?)?;
        let zf = o.z.narrow(1, 0, K)?.contiguous()?;
        let s = self.swap.forward(&zf)?.squeeze(2)?;
        let bce = ((s.relu()? - (&s * swapped)?)? + (s.abs()?.neg()?.exp()? + 1.0)?.log()?)?;
        let l_swap = ((bce * present_frag)?.sum_all()? / (present_frag.sum_all()? + 1.0)?)?;
        Ok((l_recon, l_swap))
    }
}

pub struct HeadOut {
    pub lib: Tensor,
    pub fused: Tensor,
    pub emb: Tensor,
}

/// Library head and fusion on the (frozen) tower outputs. Fusion: a non-negative weighted sum of the signal and library
/// logits (round 8), so it cannot cancel either one.
pub struct Head {
    zproj: Linear,
    frag: (Linear, Linear),
    lib: (Linear, Linear),
    /// Raw fusion weights `[a, b]` (softplus) and offset `[c]`.
    fw: Tensor,
    fb: Tensor,
    emb: Linear,
}

impl Head {
    pub fn new(c: &Cfg, vb: VarBuilder) -> Result<Self> {
        let h = c.lh;
        // softplus(0.5413) = 1.
        Ok(Self {
            zproj: linear(c.d, h, vb.pp("zproj"))?,
            frag: mlp(h + LIBF, h, h, vb.pp("frag"))?,
            lib: mlp(h + 1 + RTF + WF, h, 1, vb.pp("lib"))?,
            fw: vb.get_with_hints(2, "fuse_w", Init::Const(0.5413))?,
            fb: vb.get_with_hints(1, "fuse_b", Init::Const(0.0))?,
            emb: linear(h, EMB, vb.pp("emb"))?,
        })
    }

    pub fn forward(&self, t: &TowerOut, x: &Inputs) -> Result<HeadOut> {
        let z = t.z.narrow(1, 0, K)?.contiguous()?.detach();
        let zf = self.zproj.forward(&z)?; // [W,K,h]
        let m = run(&self.frag, &Tensor::cat(&[&zf, &x.lib], 2)?)?.gelu_erf()?;
        let pm = x.lib.narrow(2, LIBF - 1, 1)?.contiguous()?; // present [W,K,1]
        let msum = (m.broadcast_mul(&pm)?.sum(1)? * POOL_SCALE)?;
        let n = (pm.sum(1)? * POOL_SCALE)?;
        let lib = run(&self.lib, &Tensor::cat(&[&msum, &n, &x.rtf, &x.wf], 1)?)?.squeeze(1)?;
        // softplus(x) = max(x, 0) + log(1 + exp(-|x|))
        let w = (self.fw.relu()? + (self.fw.abs()?.neg()?.exp()? + 1.0)?.log()?)?;
        let both = Tensor::stack(&[&t.logit.detach(), &lib], 1)?; // [W,2]
        let fused = both.broadcast_mul(&w.unsqueeze(0)?)?.sum(1)?.broadcast_add(&self.fb)?;
        Ok(HeadOut { lib, fused, emb: self.emb.forward(&msum)? })
    }
}

/// Present-fragment mask `[W, K]`.
pub fn present_frag(x: &Inputs) -> Result<Tensor> {
    x.present.narrow(1, 0, K)?.contiguous()
}
