//! A multilayer perceptron learner, trained by hand: each minibatch's gradient is split
//! across cores in fixed row chunks.

use rayon::prelude::*;
use redeem_scoring::learn::learner::{FitError, Learner, RowsView, TrainView};
use redeem_scoring::learn::train::Sample;

/// MLP hyperparameters: ReLU hidden layers of widths `hidden`, class-balanced BCE, AdamW.
#[derive(Debug, Clone, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Mlp {
    pub hidden: Vec<usize>,
    pub epochs: usize,
    /// Epochs of a round that continues from the previous round's model.
    pub warm_epochs: usize,
    /// Rows each epoch trains on, a fresh shuffled subset per epoch; 0 trains on all rows.
    pub max_rows: usize,
    pub batch_size: usize,
    pub learning_rate: f64,
    pub weight_decay: f64,
}
impl Default for Mlp {
    fn default() -> Self {
        Self {
            hidden: vec![32, 16],
            epochs: 20,
            warm_epochs: 5,
            max_rows: 0,
            batch_size: 512,
            learning_rate: 1e-3,
            weight_decay: 1e-4,
        }
    }
}

/// One layer: inputs, outputs, row-major weights, biases.
pub type Layer = (usize, usize, Vec<f32>, Vec<f32>);

/// A fitted MLP: its layers and the feature standardisation.
#[derive(Debug, Clone)]
pub struct MlpModel {
    pub layers: Vec<Layer>,
    pub mean: Vec<f32>,
    pub sd: Vec<f32>,
}

fn mix(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e3779b97f4a7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}
fn uniform(seed: u64, i: usize) -> f32 {
    ((mix(seed.wrapping_add(i as u64)) >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0) as f32
}
impl Learner for Mlp {
    type Model = MlpModel;
    fn name(&self) -> &'static str {
        "mlp"
    }
    /// Trains `epochs` from a seeded initialisation, or `warm_epochs` continuing from `warm`
    /// (keeping its standardisation, so its weights stay valid).
    fn fit<S: Sample>(
        &self,
        view: &TrainView<'_, S>,
        warm: Option<&MlpModel>,
        seed: u64,
    ) -> Result<MlpModel, FitError> {
        let (n, np) = view.counts();
        if np == 0 || np == n {
            return Err(FitError::SingleClass { pos: np, n });
        }
        let nf = view.nf();
        let mut x = Vec::with_capacity(n * nf);
        let mut y = Vec::with_capacity(n);
        view.for_each(|row, target, _| {
            x.extend_from_slice(row);
            y.push(f32::from(u8::from(target)));
        });
        let (mean, sd) = match warm {
            Some(w) => (w.mean.clone(), w.sd.clone()),
            None => {
                let mut mean = vec![0.0f32; nf];
                let mut sd = vec![0.0f32; nf];
                for row in x.chunks(nf) {
                    mean.iter_mut()
                        .zip(row)
                        .for_each(|(m, &v)| *m += v / n as f32);
                }
                for row in x.chunks(nf) {
                    for ((s, &v), &m) in sd.iter_mut().zip(row).zip(&mean) {
                        *s += (v - m) * (v - m) / n as f32;
                    }
                }
                sd.iter_mut()
                    .for_each(|s| *s = if *s > 0.0 { s.sqrt() } else { 1.0 });
                (mean, sd)
            }
        };
        for row in x.chunks_mut(nf) {
            for ((v, &m), &s) in row.iter_mut().zip(&mean).zip(&sd) {
                *v = (*v - m) / s;
            }
        }
        let pos_weight = (n - np) as f32 / np as f32;
        let mut dims = vec![nf];
        dims.extend(self.hidden.iter().copied().filter(|&h| h > 0));
        dims.push(1);
        // The warm model's layers, or He-uniform weights from the seed and zero biases.
        let mut layers: Vec<Layer> = match warm {
            Some(m) => m.layers.clone(),
            None => dims
                .windows(2)
                .enumerate()
                .map(|(l, d)| {
                    let scale = (6.0 / d[0] as f32).sqrt();
                    let w = (0..d[0] * d[1])
                        .map(|i| uniform(seed ^ ((l as u64) << 32), i) * scale)
                        .collect();
                    (d[0], d[1], w, vec![0.0; d[1]])
                })
                .collect(),
        };
        let size: usize = layers.iter().map(|(i, o, _, _)| i * o + o).sum();
        let mut adam = AdamW {
            lr: self.learning_rate as f32,
            weight_decay: self.weight_decay as f32,
            m: vec![0.0; size],
            v: vec![0.0; size],
            t: 0,
        };
        let epochs = if warm.is_some() {
            self.warm_epochs
        } else {
            self.epochs
        };
        let mut order: Vec<usize> = (0..n).collect();
        for epoch in 0..epochs {
            order.sort_by_key(|&i| mix(seed ^ ((epoch as u64) << 32) ^ i as u64));
            let rows = if self.max_rows == 0 {
                n
            } else {
                self.max_rows.min(n)
            };
            for batch in order[..rows].chunks(self.batch_size.max(1)) {
                let coef = 1.0 / batch.len() as f32;
                // Each fixed chunk of rows gets its own gradient on its own core; summing them
                // in chunk order keeps the result independent of the thread count.
                let wt = transposed(&layers);
                let parts: Vec<Vec<f32>> = batch
                    .par_chunks(CHUNK)
                    .map(|rows| {
                        let mut g = vec![0.0; size];
                        let mut pass = Pass::new(&dims);
                        for &i in rows {
                            let w = if y[i] > 0.5 { pos_weight } else { 1.0 };
                            pass.acts[0].copy_from_slice(&x[i * nf..(i + 1) * nf]);
                            pass.forward(&layers, &wt);
                            pass.backprop(&layers, y[i], w * coef, &mut g);
                        }
                        g
                    })
                    .collect();
                let mut grad = vec![0.0; size];
                for part in &parts {
                    grad.iter_mut().zip(part).for_each(|(g, p)| *g += p);
                }
                adam.step(&mut layers, &grad);
            }
        }
        Ok(MlpModel { layers, mean, sd })
    }
    /// The output logit: a sigmoid would saturate to 1.0 in f32 and tie the best PSMs.
    fn score(&self, model: &MlpModel, rows: &RowsView<'_>, out: &mut [f32]) {
        let wt = transposed(&model.layers);
        let mut dims: Vec<usize> = model.layers.iter().map(|l| l.0).collect();
        dims.push(1);
        let mut pass = Pass::new(&dims);
        for (i, o) in out.iter_mut().enumerate().take(rows.len()) {
            let x = rows.row(i).iter().zip(model.mean.iter().zip(&model.sd));
            for (a, (&v, (&m, &s))) in pass.acts[0].iter_mut().zip(x) {
                *a = (v - m) / s;
            }
            pass.forward(&model.layers, &wt);
            *o = pass.acts[model.layers.len()][0];
        }
    }
}

/// Rows per gradient chunk, the unit of work of one core.
const CHUNK: usize = 128;

/// Each layer's weights transposed (inputs x outputs): the forward pass then adds whole rows of
/// outputs at a time, which vectorises, instead of summing dot products, which does not.
fn transposed(layers: &[Layer]) -> Vec<Vec<f32>> {
    layers
        .iter()
        .map(|(nin, nout, w, _)| {
            (0..nin * nout)
                .map(|i| w[(i % nout) * nin + i / nout])
                .collect()
        })
        .collect()
}

/// The buffers of one row's forward and backward pass, reused across rows.
struct Pass {
    /// The input of every layer, then the output logit.
    acts: Vec<Vec<f32>>,
    delta: Vec<f32>,
    prev: Vec<f32>,
}
impl Pass {
    fn new(dims: &[usize]) -> Self {
        Self {
            acts: dims.iter().map(|&d| vec![0.0; d]).collect(),
            delta: Vec::new(),
            prev: Vec::new(),
        }
    }

    /// Fills `acts` from `acts[0]`; hidden layers are ReLU.
    fn forward(&mut self, layers: &[Layer], wt: &[Vec<f32>]) {
        for (l, ((_, nout, _, b), wt)) in layers.iter().zip(wt).enumerate() {
            let (done, rest) = self.acts.split_at_mut(l + 1);
            let z = &mut rest[0];
            z.copy_from_slice(b);
            for (k, &a) in done[l].iter().enumerate() {
                if a != 0.0 {
                    axpy(z, a, &wt[k * nout..(k + 1) * nout]);
                }
            }
            if l + 1 < layers.len() {
                z.iter_mut().for_each(|v| *v = v.max(0.0));
            }
        }
    }

    /// Adds `coef` times the gradient of the binary cross-entropy with logits of the row of the
    /// last `forward` to `g` (each layer's weights, then its biases, in layer order).
    fn backprop(&mut self, layers: &[Layer], y: f32, coef: f32, g: &mut [f32]) {
        let z = self.acts[layers.len()][0];
        let p = if z >= 0.0 {
            1.0 / (1.0 + (-z).exp())
        } else {
            z.exp() / (1.0 + z.exp())
        };
        self.delta.clear();
        self.delta.push(coef * (p - y));
        let mut end = g.len();
        for (li, (nin, nout, w, _)) in layers.iter().enumerate().rev() {
            let start = end - nin * nout - nout;
            let (gw, gb) = g[start..end].split_at_mut(nin * nout);
            end = start;
            let a = &self.acts[li];
            for (j, &d) in self.delta.iter().enumerate() {
                gb[j] += d;
                axpy(&mut gw[j * nin..(j + 1) * nin], d, a);
            }
            if li > 0 {
                self.prev.clear();
                self.prev.resize(*nin, 0.0);
                for (j, &d) in self.delta.iter().enumerate().take(*nout) {
                    axpy(&mut self.prev, d, &w[j * nin..(j + 1) * nin]);
                }
                for (d, &x) in self.prev.iter_mut().zip(a) {
                    if x <= 0.0 {
                        *d = 0.0;
                    }
                }
                std::mem::swap(&mut self.delta, &mut self.prev);
            }
        }
    }
}

/// `y += a x`.
fn axpy(y: &mut [f32], a: f32, x: &[f32]) {
    y.iter_mut().zip(x).for_each(|(y, x)| *y += a * x);
}

/// AdamW with decoupled weight decay (beta 0.9 / 0.999, eps 1e-8).
struct AdamW {
    lr: f32,
    weight_decay: f32,
    m: Vec<f32>,
    v: Vec<f32>,
    t: i32,
}
impl AdamW {
    fn step(&mut self, layers: &mut [Layer], grad: &[f32]) {
        let (b1, b2) = (0.9f32, 0.999f32);
        self.t += 1;
        let (c1, c2) = (1.0 - b1.powi(self.t), 1.0 - b2.powi(self.t));
        let params = layers
            .iter_mut()
            .flat_map(|(_, _, w, b)| w.iter_mut().chain(b.iter_mut()));
        for (((p, &g), m), v) in params.zip(grad).zip(&mut self.m).zip(&mut self.v) {
            *p *= 1.0 - self.lr * self.weight_decay;
            *m = b1 * *m + (1.0 - b1) * g;
            *v = b2 * *v + (1.0 - b2) * g * g;
            *p -= self.lr * (*m / c1) / ((*v / c2).sqrt() + 1e-8);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    struct Data(Vec<Vec<f32>>, Vec<bool>);
    impl Sample for Data {
        fn len(&self) -> usize {
            self.0.len()
        }
        fn nf(&self) -> usize {
            self.0[0].len()
        }
        fn row(&self, i: usize) -> &[f32] {
            &self.0[i]
        }
        fn unit(&self, i: usize) -> u64 {
            i as u64
        }
        fn is_target(&self, i: usize) -> bool {
            self.1[i]
        }
        fn group(&self, _: usize) -> u32 {
            0
        }
    }
    #[test]
    fn nonlinear_rule_is_learned() {
        let rows: Vec<Vec<f32>> = (0..200)
            .map(|i| {
                let x = -2.0 + 4.0 * i as f32 / 199.0;
                vec![x]
            })
            .collect();
        let y = rows.iter().map(|r| r[0].abs() > 1.0).collect();
        let d = Data(rows, y);
        let folds = vec![1; d.len()];
        let names = vec!["x".into()];
        let m = Mlp {
            hidden: vec![8],
            epochs: 100,
            warm_epochs: 0,
            max_rows: 0,
            batch_size: 32,
            learning_rate: 0.01,
            weight_decay: 0.0,
        };
        let model = m
            .fit(&TrainView::new(&d, &folds, 0, None, &names), None, 7)
            .unwrap();
        let refs: Vec<&[f32]> = d.0.iter().map(Vec::as_slice).collect();
        let mut out = vec![0.; refs.len()];
        m.score(&model, &RowsView::Refs { rows: &refs }, &mut out);
        assert!(out[0] > out[100] && out[198] > out[100]);
    }
    #[test]
    fn deterministic() {
        let rows: Vec<Vec<f32>> = (0..40).map(|i| vec![i as f32]).collect();
        let y = (0..40).map(|i| i > 20).collect();
        let d = Data(rows, y);
        let folds = vec![1; d.len()];
        let names = vec!["x".into()];
        let m = Mlp::default();
        let v = TrainView::new(&d, &folds, 0, None, &names);
        let a = m.fit(&v, None, 9).unwrap();
        let b = m.fit(&v, None, 9).unwrap();
        assert_eq!(a.layers, b.layers);
    }
}
