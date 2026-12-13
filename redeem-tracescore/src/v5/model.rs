//! v5 model: window encoder, context attention and heads.

use candle_core::{Module, Result, Tensor, D};
use candle_nn::{
    conv1d, layer_norm, linear, ops::softmax_last_dim, Conv1d, Conv1dConfig, Init, LayerNorm, Linear, VarBuilder,
};
use serde::{Deserialize, Serialize};

use super::{CH, EDGE, EMB, K, KN, SCAL, T, TIM, TMETA, TOK};

const LN_EPS: f64 = 1e-5;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Cfg {
    /// Token and window width.
    pub d: usize,
    pub heads: usize,
    /// Channels of the first temporal convolutions and of the token-time features.
    pub conv: usize,
    pub tc: usize,
    pub enc_layers: usize,
    pub ctx_layers: usize,
    pub ff: usize,
}

impl Default for Cfg {
    fn default() -> Self {
        Self { d: 96, heads: 4, conv: 48, tc: 64, enc_layers: 2, ctx_layers: 2, ff: 192 }
    }
}

struct Mha {
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    heads: usize,
    dh: usize,
}

impl Mha {
    fn new(d: usize, heads: usize, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            q: linear(d, d, vb.pp("q"))?,
            k: linear(d, d, vb.pp("k"))?,
            v: linear(d, d, vb.pp("v"))?,
            o: linear(d, d, vb.pp("o"))?,
            heads,
            dh: d / heads,
        })
    }

    /// `xq [B,Tq,d]`, `xkv [B,Tk,d]`, `bias [B,Tk]` (additive per key) -> `[B,Tq,d]`.
    fn forward(&self, xq: &Tensor, xkv: &Tensor, bias: &Tensor) -> Result<Tensor> {
        let (b, tq, d) = xq.dims3()?;
        let tk = xkv.dim(1)?;
        let split = |x: Tensor, t: usize| x.reshape((b, t, self.heads, self.dh))?.transpose(1, 2)?.contiguous();
        let q = split(self.q.forward(xq)?, tq)?;
        let k = split(self.k.forward(xkv)?, tk)?;
        let v = split(self.v.forward(xkv)?, tk)?;
        let s = (q.matmul(&k.transpose(2, 3)?.contiguous()?)? * (1.0 / (self.dh as f64).sqrt()))?;
        let s = s.broadcast_add(&bias.reshape((b, 1, 1, tk))?)?;
        let a = softmax_last_dim(&s)?;
        let o = a.matmul(&v)?.transpose(1, 2)?.contiguous()?.reshape((b, tq, d))?;
        self.o.forward(&o)
    }
}

/// Pre-norm attention block; `kv` = None is self-attention.
struct Block {
    ln_q: LayerNorm,
    ln_kv: Option<LayerNorm>,
    attn: Mha,
    ln2: LayerNorm,
    ff1: Linear,
    ff2: Linear,
}

impl Block {
    fn new(c: &Cfg, cross: bool, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            ln_q: layer_norm(c.d, LN_EPS, vb.pp("ln_q"))?,
            ln_kv: if cross { Some(layer_norm(c.d, LN_EPS, vb.pp("ln_kv"))?) } else { None },
            attn: Mha::new(c.d, c.heads, vb.pp("attn"))?,
            ln2: layer_norm(c.d, LN_EPS, vb.pp("ln2"))?,
            ff1: linear(c.d, c.ff, vb.pp("ff1"))?,
            ff2: linear(c.ff, c.d, vb.pp("ff2"))?,
        })
    }

    fn forward(&self, x: &Tensor, kv: Option<&Tensor>, bias: &Tensor) -> Result<Tensor> {
        let q = self.ln_q.forward(x)?;
        let a = match (kv, &self.ln_kv) {
            (Some(kv), Some(ln)) => self.attn.forward(&q, &ln.forward(kv)?, bias)?,
            _ => self.attn.forward(&q, &q, bias)?,
        };
        let x = (x + a)?;
        let f = self.ff2.forward(&self.ff1.forward(&self.ln2.forward(&x)?)?.gelu_erf()?)?;
        x + f
    }
}

fn mlp(d: usize, out: usize, vb: VarBuilder) -> Result<(Linear, Linear)> {
    Ok((linear(d, d / 2, vb.pp("l1"))?, linear(d / 2, out, vb.pp("l2"))?))
}

fn run_mlp(m: &(Linear, Linear), x: &Tensor) -> Result<Tensor> {
    m.1.forward(&m.0.forward(x)?.gelu_erf()?)
}

/// Encoder outputs.
pub struct EncOut {
    /// `[W, d]` window embedding (CLS).
    pub h: Tensor,
    /// `[W, TOK + 1, d]` token embeddings (CLS first).
    pub z: Tensor,
    /// `[W * TOK, tc, T]` token-time features.
    pub tf: Tensor,
}

pub struct Model {
    pub cfg: Cfg,
    conv1: Conv1d,
    conv2: Conv1d,
    conv3: Conv1d,
    mix: Conv1d,
    tpool: Linear,
    pos: Tensor,
    tproj: Linear,
    meta_emb: Linear,
    im_emb: Linear,
    scal_emb: Linear,
    enc: Vec<Block>,
    ln_out: LayerNorm,
    // Self-supervised heads.
    recon: Conv1d,
    swap: Linear,
    lib: Linear,
    // Context and score heads.
    edge_emb: Linear,
    null: Tensor,
    ctx: Vec<Block>,
    ln_ctx: LayerNorm,
    head0: (Linear, Linear),
    head: (Linear, Linear),
    emb: Linear,
}

impl Model {
    pub fn new(cfg: Cfg, vb: VarBuilder) -> Result<Self> {
        let c = &cfg;
        let p = |pad: usize, dil: usize| Conv1dConfig { padding: pad, dilation: dil, ..Default::default() };
        Ok(Self {
            conv1: conv1d(CH, c.conv, 5, p(2, 1), vb.pp("conv1"))?,
            conv2: conv1d(c.conv, c.conv, 5, p(4, 2), vb.pp("conv2"))?,
            conv3: conv1d(c.conv, c.tc, 3, p(1, 1), vb.pp("conv3"))?,
            mix: conv1d(2 * c.tc, c.tc, 3, p(1, 1), vb.pp("mix"))?,
            tpool: linear(c.tc, 1, vb.pp("tpool"))?,
            pos: vb.get_with_hints(T, "pos", Init::Const(0.0))?,
            tproj: linear(2 * c.tc, c.d, vb.pp("tproj"))?,
            meta_emb: linear(TMETA, c.d, vb.pp("meta_emb"))?,
            im_emb: linear(TIM, c.d, vb.pp("im_emb"))?,
            scal_emb: linear(SCAL, c.d, vb.pp("scal_emb"))?,
            enc: (0..c.enc_layers).map(|i| Block::new(c, false, vb.pp(format!("enc{i}")))).collect::<Result<_>>()?,
            ln_out: layer_norm(c.d, LN_EPS, vb.pp("ln_out"))?,
            recon: conv1d(c.tc, 1, 1, Default::default(), vb.pp("recon"))?,
            swap: linear(c.d, 1, vb.pp("swap"))?,
            lib: linear(c.d, 1, vb.pp("lib"))?,
            edge_emb: linear(EDGE, c.d, vb.pp("edge_emb"))?,
            null: vb.get_with_hints((1, 1, c.d), "null", Init::Randn { mean: 0.0, stdev: 0.02 })?,
            ctx: (0..c.ctx_layers).map(|i| Block::new(c, true, vb.pp(format!("ctx{i}")))).collect::<Result<_>>()?,
            ln_ctx: layer_norm(c.d, LN_EPS, vb.pp("ln_ctx"))?,
            head0: mlp(c.d, 1, vb.pp("head0"))?,
            head: mlp(c.d, 1, vb.pp("head"))?,
            emb: linear(c.d, EMB, vb.pp("emb"))?,
            cfg,
        })
    }

    /// `tok [W,TOK,CH,T]`, `meta [W,TOK,TMETA]`, `im [W,TOK,TIM]`, `scal [W,SCAL]`, `bias [W,TOK+1]`.
    pub fn encode(&self, tok: &Tensor, meta: &Tensor, im: &Tensor, scal: &Tensor, bias: &Tensor) -> Result<EncOut> {
        let c = &self.cfg;
        let w = tok.dim(0)?;
        let x = tok.reshape((w * TOK, CH, T))?;
        let x = self.conv1.forward(&x)?.gelu_erf()?;
        let x = self.conv2.forward(&x)?.gelu_erf()?;
        let x = self.conv3.forward(&x)?.gelu_erf()?.reshape((w, TOK, c.tc, T))?;
        // Library-weighted consensus of the fragment tokens, given to every token (co-elution).
        let wts = softmax_last_dim(&bias.narrow(1, 1, K)?.contiguous()?)?.reshape((w, K, 1, 1))?;
        let cons = x.narrow(1, 0, K)?.contiguous()?.broadcast_mul(&wts)?.sum(1)?.unsqueeze(1)?.broadcast_as((w, TOK, c.tc, T))?;
        let y = Tensor::cat(&[&x, &cons.contiguous()?], 2)?.reshape((w * TOK, 2 * c.tc, T))?;
        let tf = self.mix.forward(&y)?.gelu_erf()?;
        let tt = tf.transpose(1, 2)?.contiguous()?; // [W*TOK, T, tc]
        let logits = self.tpool.forward(&tt)?.squeeze(2)?.broadcast_add(&self.pos)?;
        let a = softmax_last_dim(&logits)?.unsqueeze(1)?;
        let pooled = a.matmul(&tt)?.squeeze(1)?;
        let centre = tt.narrow(1, T / 2, 1)?.squeeze(1)?.contiguous()?;
        let e = self.tproj.forward(&Tensor::cat(&[&pooled, &centre], 1)?)?.reshape((w, TOK, c.d))?;
        let e = ((e + self.meta_emb.forward(meta)?)? + self.im_emb.forward(im)?)?;
        let cls = self.scal_emb.forward(scal)?.unsqueeze(1)?;
        let mut z = Tensor::cat(&[&cls, &e], 1)?;
        for b in &self.enc {
            z = b.forward(&z, None, bias)?;
        }
        let z = self.ln_out.forward(&z)?;
        let h = z.narrow(1, 0, 1)?.squeeze(1)?.contiguous()?;
        Ok(EncOut { h, z, tf })
    }

    /// Self-supervised losses (reconstruction MSE, swap BCE, library CE) of an augmented batch.
    pub fn ssl_losses(
        &self,
        o: &EncOut,
        recon: &Tensor,
        recon_mask: &Tensor,
        swapped: &Tensor,
        present: &Tensor,
        lib: &Tensor,
        lib_hidden: &Tensor,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        let c = &self.cfg;
        let w = recon.dim(0)?;
        let frag_tf = o.tf.reshape((w, TOK, c.tc, T))?.narrow(1, 0, K)?.contiguous()?.reshape((w * K, c.tc, T))?;
        let pred = self.recon.forward(&frag_tf)?.reshape((w, K, T))?;
        let se = ((pred - recon)?.sqr()? * recon_mask)?.sum_all()?;
        let l_recon = (se / (recon_mask.sum_all()? + 1.0)?)?;
        let tokz = o.z.narrow(1, 1, K)?.contiguous()?;
        let s_logit = self.swap.forward(&tokz)?.squeeze(2)?;
        let bce = (s_logit.relu()? - (&s_logit * swapped)?)? + (s_logit.abs()?.neg()?.exp()? + 1.0)?.log()?;
        let l_swap = ((bce? * present)?.sum_all()? / (present.sum_all()? + 1.0)?)?;
        let l_logit = self.lib.forward(&tokz)?.squeeze(2)?;
        let l_logit = (l_logit + ((present - 1.0)? * 1e4)?)?;
        let logp = candle_nn::ops::log_softmax(&l_logit, D::Minus1)?;
        let ce = (lib * logp)?.sum(1)?.neg()?;
        let l_lib = ((ce * lib_hidden)?.sum_all()? / (lib_hidden.sum_all()? + 1.0)?)?;
        Ok((l_recon, l_swap, l_lib))
    }

    /// Encoder-only logit `[W]` of window embeddings `h [W,d]`.
    pub fn logit0(&self, h: &Tensor) -> Result<Tensor> {
        run_mlp(&self.head0, h)?.squeeze(1)
    }

    /// Context pass. `hs [B,d]` anchor embeddings, `hn [B,KN,d]` neighbour embeddings, `edge [B,KN,EDGE]`,
    /// `nmask [B,KN]`. Returns `(logit [B], embedding [B,EMB])`.
    pub fn context(&self, hs: &Tensor, hn: &Tensor, edge: &Tensor, nmask: &Tensor) -> Result<(Tensor, Tensor)> {
        let b = hs.dim(0)?;
        let d = self.cfg.d;
        let kv = (hn + self.edge_emb.forward(edge)?)?;
        let kv = Tensor::cat(&[&self.null.broadcast_as((b, 1, d))?.contiguous()?, &kv], 1)?;
        let bias = Tensor::cat(&[&nmask.narrow(1, 0, 1)?.zeros_like()?, &((nmask - 1.0)? * 1e4)?], 1)?;
        let mut z = hs.unsqueeze(1)?;
        for blk in &self.ctx {
            z = blk.forward(&z, Some(&kv), &bias)?;
        }
        let z = self.ln_ctx.forward(&z.squeeze(1)?)?;
        Ok((run_mlp(&self.head, &z)?.squeeze(1)?, self.emb.forward(&z)?))
    }

    /// Split encoder outputs of a context batch (`B * (1 + KN)` windows, anchor first) into anchors and neighbours.
    pub fn split(&self, h: &Tensor, b: usize) -> Result<(Tensor, Tensor)> {
        let hr = h.reshape((b, 1 + KN, self.cfg.d))?;
        Ok((hr.narrow(1, 0, 1)?.squeeze(1)?.contiguous()?, hr.narrow(1, 1, KN)?.contiguous()?))
    }
}
