//! Multi-layer, optionally bidirectional LSTM matching `torch.nn.LSTM(batch_first=True)`.
//!
//! Weights use PyTorch names (`weight_ih_l{k}`, `weight_hh_l{k}`, `bias_ih_l{k}`, `bias_hh_l{k}`,
//! with a `_reverse` suffix for the backward direction), so PyTorch and AlphaPeptDeep checkpoints
//! load unchanged.
//!
//! The input projection of a whole layer (every step, both directions) is one matmul, so each
//! time step is one `(B, H) x (H, 4H)` matmul plus the gates. All four gates come from a single
//! sigmoid (see [`LstmLayer`]). Everything is a tensor op on the stored weights, so gradients
//! reach the input and every weight, and optimizer updates are seen by the next forward.

use candle_core::{DType, Device, IndexOp, Result, Tensor};
use candle_nn::{ops::sigmoid, Module, VarBuilder};

/// Shape of an [`Lstm`] beyond its input and hidden sizes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LstmConfig {
    pub num_layers: usize,
    pub bidirectional: bool,
}

impl LstmConfig {
    /// `D`: 2 if bidirectional, else 1.
    pub fn directions(&self) -> usize {
        1 + self.bidirectional as usize
    }
}

impl Default for LstmConfig {
    fn default() -> Self {
        Self {
            num_layers: 1,
            bidirectional: true,
        }
    }
}

/// Weights of one direction of one layer, as stored (the optimizer updates these in place).
#[derive(Debug, Clone)]
struct Direction {
    w_ih: Tensor,
    w_hh: Tensor,
    b_ih: Tensor,
    b_hh: Tensor,
}

#[derive(Debug, Clone)]
struct LstmLayer {
    directions: Vec<Direction>,
    /// `(4H)`: 2 on the cell-gate rows, 1 elsewhere. Pre-scaling the cell gate lets one
    /// sigmoid produce every gate, since `tanh(x) = 2 * sigmoid(2x) - 1`.
    gate_scale: Tensor,
}

/// `tanh` through `sigmoid`, which is several times faster on candle's CPU backend.
fn tanh(x: &Tensor) -> Result<Tensor> {
    sigmoid(&x.affine(2., 0.)?)?.affine(2., -1.)
}

impl LstmLayer {
    fn new(
        in_dim: usize,
        hidden: usize,
        layer: usize,
        directions: usize,
        vb: &VarBuilder,
    ) -> Result<Self> {
        let bound = 1. / (hidden as f64).sqrt();
        let init = candle_nn::Init::Uniform {
            lo: -bound,
            up: bound,
        };
        let directions = ["", "_reverse"][..directions]
            .iter()
            .map(|suffix| {
                let get = |shape: &[usize], name: &str| {
                    vb.get_with_hints(shape, &format!("{name}_l{layer}{suffix}"), init)
                };
                Ok(Direction {
                    w_ih: get(&[4 * hidden, in_dim], "weight_ih")?,
                    w_hh: get(&[4 * hidden, hidden], "weight_hh")?,
                    b_ih: get(&[4 * hidden], "bias_ih")?,
                    b_hh: get(&[4 * hidden], "bias_hh")?,
                })
            })
            .collect::<Result<_>>()?;
        let scale: Vec<f32> = (0..4 * hidden)
            .map(|i| if i / hidden == 2 { 2. } else { 1. })
            .collect();
        let gate_scale = Tensor::new(scale, vb.device())?.to_dtype(vb.dtype())?;
        Ok(Self {
            directions,
            gate_scale,
        })
    }

    /// `xs`: `(B, T, in)`, `h0`/`c0`: `(D, B, H)`. Returns `(B, T, D * H)` and the final `(h, c)`.
    fn forward(&self, xs: &Tensor, h0: &Tensor, c0: &Tensor) -> Result<(Tensor, Tensor, Tensor)> {
        let (b, t, _) = xs.dims3()?;
        let d = self.directions.len();
        let h4 = self.gate_scale.dim(0)?;
        let rows = |w: &Tensor| w.broadcast_mul(&self.gate_scale.unsqueeze(1)?);

        // Input projection of every step and direction in one matmul: (T, D, B, 4H).
        let w_ih = self
            .directions
            .iter()
            .map(|w| rows(&w.w_ih))
            .collect::<Result<Vec<_>>>()?;
        let bias = self
            .directions
            .iter()
            .map(|w| (&w.b_ih + &w.b_hh)?.mul(&self.gate_scale))
            .collect::<Result<Vec<_>>>()?;
        let gates_x = xs
            .reshape((b * t, ()))?
            .matmul(&Tensor::cat(&w_ih, 0)?.t()?)?
            .broadcast_add(&Tensor::cat(&bias, 0)?)?
            .reshape((b, t, d, h4))?
            .permute((1, 2, 0, 3))?
            .contiguous()?;

        let (mut out, mut hn, mut cn) = (vec![], vec![], vec![]);
        for (k, w) in self.directions.iter().enumerate() {
            let w_hh_t = rows(&w.w_hh)?.t()?.contiguous()?;
            let (hs, h, c) = recur(
                &gates_x.i((.., k))?,
                &w_hh_t,
                h0.get(k)?,
                c0.get(k)?,
                k == 1,
            )?;
            out.push(Tensor::stack(&hs, 1)?);
            hn.push(h);
            cn.push(c);
        }
        Ok((
            Tensor::cat(&out, 2)?,
            Tensor::stack(&hn, 0)?,
            Tensor::stack(&cn, 0)?,
        ))
    }
}

/// One direction over `gates_x` `(T, B, 4H)`, reading it backwards in time if `reverse`.
/// Returns the hidden state of every step in input order and the final `(h, c)`.
fn recur(
    gates_x: &Tensor,
    w_hh_t: &Tensor,
    mut h: Tensor,
    mut c: Tensor,
    reverse: bool,
) -> Result<(Vec<Tensor>, Tensor, Tensor)> {
    let (t, _, h4) = gates_x.dims3()?;
    let hidden = h4 / 4;
    let mut hs = Vec::with_capacity(t);
    for step in 0..t {
        let step = if reverse { t - 1 - step } else { step };
        let act = sigmoid(&(gates_x.i(step)? + h.matmul(w_hh_t)?)?)?;
        let gate = |k: usize| act.narrow(1, k * hidden, hidden);
        let cell = gate(2)?.affine(2., -1.)?;
        c = ((gate(1)? * &c)? + (gate(0)? * cell)?)?;
        h = (gate(3)? * tanh(&c)?)?;
        hs.push(h.clone());
    }
    if reverse {
        hs.reverse();
    }
    Ok((hs, h, c))
}

/// Stacked LSTM over `(batch, seq, features)` input, as `torch.nn.LSTM(batch_first=True)`.
#[derive(Debug, Clone)]
pub struct Lstm {
    layers: Vec<LstmLayer>,
    hidden_size: usize,
    config: LstmConfig,
}

impl Lstm {
    pub fn new(
        input_size: usize,
        hidden_size: usize,
        config: LstmConfig,
        vb: VarBuilder,
    ) -> Result<Self> {
        let directions = config.directions();
        let layers = (0..config.num_layers)
            .map(|k| {
                let in_dim = if k == 0 {
                    input_size
                } else {
                    directions * hidden_size
                };
                LstmLayer::new(in_dim, hidden_size, k, directions, &vb)
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            layers,
            hidden_size,
            config,
        })
    }

    pub fn hidden_size(&self) -> usize {
        self.hidden_size
    }

    pub fn config(&self) -> LstmConfig {
        self.config
    }

    /// Output width: `hidden_size` times the number of directions.
    pub fn output_size(&self) -> usize {
        self.config.directions() * self.hidden_size
    }

    /// Runs the LSTM from initial states `(h0, c0)` of shape `(num_layers * D, B or 1, H)` in
    /// PyTorch order (layer-major, forward before backward). Returns the last layer's output
    /// `(B, T, D * H)` and the final `(h_n, c_n)`, each `(num_layers * D, B, H)`.
    pub fn forward_with_state(
        &self,
        xs: &Tensor,
        h0: &Tensor,
        c0: &Tensor,
    ) -> Result<(Tensor, (Tensor, Tensor))> {
        let b = xs.dim(0)?;
        let d = self.config.directions();
        let shape = (self.layers.len() * d, b, self.hidden_size);
        let (h0, c0) = (h0.broadcast_as(shape)?, c0.broadcast_as(shape)?);
        let mut x = xs.clone();
        let (mut hn, mut cn) = (vec![], vec![]);
        for (k, layer) in self.layers.iter().enumerate() {
            let init = |s: &Tensor| s.narrow(0, k * d, d)?.contiguous();
            let (out, h, c) = layer.forward(&x, &init(&h0)?, &init(&c0)?)?;
            x = out;
            hn.push(h);
            cn.push(c);
        }
        Ok((x, (Tensor::cat(&hn, 0)?, Tensor::cat(&cn, 0)?)))
    }

    fn zero_state(&self, dtype: DType, device: &Device) -> Result<Tensor> {
        let n = self.layers.len() * self.config.directions();
        Tensor::zeros((n, 1, self.hidden_size), dtype, device)
    }
}

impl Module for Lstm {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let zero = self.zero_state(xs.dtype(), xs.device())?;
        Ok(self.forward_with_state(xs, &zero, &zero)?.0)
    }
}

/// Checks the fused weights against a plain step-by-step LSTM written from the PyTorch equations.
/// Parity with `torch.nn.LSTM` itself is `tests/lstm_parity.rs`, and with AlphaPeptDeep's
/// pretrained CNN-LSTM models redeem-peptdeep's `tests/pretrained_parity.rs`.
#[cfg(test)]
mod tests {
    use super::*;
    use candle_nn::VarMap;

    fn reference(
        xs: &Tensor,
        vb: &VarBuilder,
        hidden: usize,
        layers: usize,
        bidirectional: bool,
    ) -> Result<Tensor> {
        let (b, t, _) = xs.dims3()?;
        let mut x = xs.clone();
        for k in 0..layers {
            let in_dim = x.dim(2)?;
            let mut outs = vec![];
            for suffix in ["", "_reverse"]
                .into_iter()
                .take(1 + bidirectional as usize)
            {
                let g = |s: &[usize], n: &str| vb.get(s, &format!("{n}_l{k}{suffix}"));
                let w_ih = g(&[4 * hidden, in_dim], "weight_ih")?;
                let w_hh = g(&[4 * hidden, hidden], "weight_hh")?;
                let bias = (g(&[4 * hidden], "bias_ih")? + g(&[4 * hidden], "bias_hh")?)?;
                let mut h = Tensor::zeros((b, hidden), DType::F32, xs.device())?;
                let mut c = h.clone();
                let mut hs = vec![None; t];
                let order: Vec<usize> = match suffix {
                    "" => (0..t).collect(),
                    _ => (0..t).rev().collect(),
                };
                for s in order {
                    let gates = (x.i((.., s))?.matmul(&w_ih.t()?)? + h.matmul(&w_hh.t()?)?)?
                        .broadcast_add(&bias)?;
                    let ch = gates.chunk(4, 1)?;
                    c = ((sigmoid(&ch[1])? * &c)? + (sigmoid(&ch[0])? * ch[2].tanh()?)?)?;
                    h = (sigmoid(&ch[3])? * c.tanh()?)?;
                    hs[s] = Some(h.clone());
                }
                let hs: Vec<Tensor> = hs.into_iter().flatten().collect();
                outs.push(Tensor::stack(&hs, 1)?);
            }
            x = Tensor::cat(&outs, 2)?;
        }
        Ok(x)
    }

    #[test]
    fn matches_step_by_step_reference() -> Result<()> {
        let device = Device::Cpu;
        for (layers, bidirectional) in [(1, false), (1, true), (3, true), (2, false)] {
            let varmap = VarMap::new();
            let vb = VarBuilder::from_varmap(&varmap, DType::F32, &device);
            let config = LstmConfig {
                num_layers: layers,
                bidirectional,
            };
            let lstm = Lstm::new(5, 4, config, vb.clone())?;
            let xs = Tensor::randn(0f32, 1., (3, 7, 5), &device)?;
            let want = reference(&xs, &vb, 4, layers, bidirectional)?;
            let got = lstm.forward(&xs)?;
            assert_eq!(got.dims(), want.dims());
            let diff = (got - want)?.abs()?.max_all()?.to_scalar::<f32>()?;
            assert!(
                diff < 1e-5,
                "layers {layers} bidirectional {bidirectional}: {diff}"
            );
        }
        Ok(())
    }

    #[test]
    fn gradients_reach_input_and_weights() -> Result<()> {
        let device = Device::Cpu;
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &device);
        let lstm = Lstm::new(
            3,
            4,
            LstmConfig {
                num_layers: 2,
                bidirectional: true,
            },
            vb,
        )?;
        let xs = candle_core::Var::from_tensor(&Tensor::randn(0f32, 1., (2, 5, 3), &device)?)?;
        // Only the first output step of the backward direction depends on xs[:, 1..] through
        // the reversed recurrence, so a zero gradient there means the reversal broke autograd.
        let loss = lstm.forward(&xs)?.i((.., 0, 4..))?.sum_all()?;
        let grads = loss.backward()?;
        let gx = grads.get(&xs).unwrap().i((.., 1..))?.abs()?.sum_all()?;
        assert!(gx.to_scalar::<f32>()? > 0.);
        for var in varmap.all_vars() {
            assert!(grads.get(&var).is_some());
        }
        // Weights are read at forward time, so an optimizer step is visible to the next call.
        let before = lstm.forward(&xs)?;
        for var in varmap.all_vars() {
            var.set(&var.zeros_like()?)?;
        }
        let diff = (lstm.forward(&xs)? - before)?.abs()?.sum_all()?;
        assert!(diff.to_scalar::<f32>()? > 0.);
        Ok(())
    }
}
