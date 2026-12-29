//! A multilayer perceptron learner, trained by hand: each minibatch's gradient is split
//! across cores in fixed row chunks.

use crate::gbdt::calibrate;
use gemm::{gemm, Parallelism};
use rayon::prelude::*;
use redeem_scoring::learn::learner::{FitError, Learner, RowsView, TrainView};
use redeem_scoring::learn::train::Sample;
use redeem_scoring::{MfnOpts, Svm};

/// An optional linear margin added to the network's output logit.
#[derive(Debug, Clone, Copy, PartialEq, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Base {
    None,
    Svm,
}

/// MLP hyperparameters: ReLU hidden layers of widths `hidden`, class-balanced BCE, AdamW.
/// Defaults use an SVM base, hidden `[16]`, 10 epochs, and learning rate 3e-4. On 3 Astral
/// peptide-shuffle entrapment databases across 3 seeds, precursor folds gave 1.02% mean and
/// 1.07% worst entrapment FDP, matching SVM, with 2.6% more IDs at true 1% FDP; UPS1 was 2.01%.
#[derive(Debug, Clone, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Mlp {
    pub base: Base,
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
            base: Base::Svm,
            hidden: vec![16],
            epochs: 10,
            warm_epochs: 5,
            max_rows: 0,
            batch_size: 512,
            learning_rate: 3e-4,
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
    pub base: Option<Vec<f64>>,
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
        let base = if self.base == Base::Svm {
            let svm = Svm {
                opts: MfnOpts::default(),
                cpos: 1.0,
                cneg: 1.0,
            }
            .fit(view, None, seed)?;
            let s: Vec<f64> = (0..n)
                .map(|i| {
                    svm.w[nf]
                        + x[i * nf..(i + 1) * nf]
                            .iter()
                            .zip(&svm.w)
                            .map(|(&v, &w)| f64::from(v) * w)
                            .sum::<f64>()
                })
                .collect();
            let labels: Vec<usize> = y.iter().map(|&v| usize::from(v > 0.5)).collect();
            let (a, b) = calibrate(&s, &labels);
            let mut w = svm.w;
            w.iter_mut().for_each(|v| *v *= a);
            w[nf] += b;
            Some(w)
        } else {
            None
        };
        let base_offset: Vec<f32> = if let Some(ref w) = base {
            let svm_scores: Vec<f64> = (0..n)
                .map(|i| {
                    w[nf]
                        + x[i * nf..(i + 1) * nf]
                            .iter()
                            .zip(&w[..nf])
                            .map(|(&v, &ww)| f64::from(v) * ww)
                            .sum::<f64>()
                })
                .collect();
            svm_scores.iter().map(|&v| v as f32).collect()
        } else {
            vec![0.0; n]
        };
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
                        let input = rows
                            .iter()
                            .flat_map(|&i| x[i * nf..(i + 1) * nf].iter().copied())
                            .collect();
                        let mut acts = forward(input, rows.len(), &layers, &wt);
                        for (z, &i) in acts[layers.len()].iter_mut().zip(rows) {
                            *z += base_offset[i];
                        }
                        // d loss / d logit of each row: coef * class weight * (sigmoid(z) - y).
                        let delta = rows
                            .iter()
                            .zip(&acts[layers.len()])
                            .map(|(&i, &z)| {
                                let w = if y[i] > 0.5 { pos_weight } else { 1.0 };
                                coef * w * (sigmoid(z) - y[i])
                            })
                            .collect();
                        backward(&acts, delta, &layers, size)
                    })
                    .collect();
                let mut grad = vec![0.0; size];
                for part in &parts {
                    grad.iter_mut().zip(part).for_each(|(g, p)| *g += p);
                }
                adam.step(&mut layers, &grad);
            }
        }
        Ok(MlpModel {
            layers,
            mean,
            sd,
            base,
        })
    }
    /// The output logit: a sigmoid would saturate to 1.0 in f32 and tie the best PSMs.
    fn score(&self, model: &MlpModel, rows: &RowsView<'_>, out: &mut [f32]) {
        let wt = transposed(&model.layers);
        let nf = model.mean.len();
        let input = (0..rows.len())
            .flat_map(|i| {
                rows.row(i)
                    .iter()
                    .zip(&model.mean)
                    .zip(&model.sd)
                    .map(|((&v, &m), &s)| (v - m) / s)
            })
            .collect::<Vec<_>>();
        debug_assert_eq!(input.len(), rows.len() * nf);
        let acts = forward(input, rows.len(), &model.layers, &wt);
        for ((o, &z), i) in out
            .iter_mut()
            .zip(&acts[model.layers.len()])
            .zip(0..rows.len())
        {
            let offset = model
                .base
                .as_ref()
                .map(|w| {
                    w[nf]
                        + rows
                            .row(i)
                            .iter()
                            .zip(&w[..nf])
                            .map(|(&v, &ww)| f64::from(v) * ww)
                            .sum::<f64>()
                })
                .unwrap_or(0.0);
            *o = z + offset as f32;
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

/// `c = a b` for row-major `c` (m x n) and `a` (m x k), `b` (k x n) given by their (row,
/// column) strides; single-threaded, as each chunk already has its own core.
fn matmul(
    c: &mut [f32],
    (m, n, k): (usize, usize, usize),
    a: &[f32],
    sa: (isize, isize),
    b: &[f32],
    sb: (isize, isize),
) {
    debug_assert!(c.len() >= m * n);
    // SAFETY: the strides and sizes describe `c`, `a` and `b` within their lengths.
    unsafe {
        gemm(
            m,
            n,
            k,
            c.as_mut_ptr(),
            1,
            n as isize,
            false,
            a.as_ptr(),
            sa.1,
            sa.0,
            b.as_ptr(),
            sb.1,
            sb.0,
            0.0,
            1.0,
            false,
            false,
            false,
            Parallelism::None,
        );
    }
}

fn sigmoid(z: f32) -> f32 {
    if z >= 0.0 {
        1.0 / (1.0 + (-z).exp())
    } else {
        z.exp() / (1.0 + z.exp())
    }
}

/// The activations of `rows` input rows (row-major): the input of every layer, then the output
/// logits; hidden layers are ReLU.
fn forward(input: Vec<f32>, rows: usize, layers: &[Layer], wt: &[Vec<f32>]) -> Vec<Vec<f32>> {
    let mut acts = vec![input];
    for (l, ((nin, nout, _, bias), w)) in layers.iter().zip(wt).enumerate() {
        let mut z = vec![0.0; rows * nout];
        matmul(
            &mut z,
            (rows, *nout, *nin),
            &acts[l],
            (*nin as isize, 1),
            w,
            (*nout as isize, 1),
        );
        for row in z.chunks_mut(*nout) {
            row.iter_mut().zip(bias).for_each(|(z, &b)| *z += b);
            if l + 1 < layers.len() {
                row.iter_mut().for_each(|z| *z = z.max(0.0));
            }
        }
        acts.push(z);
    }
    acts
}

/// The gradient (each layer's weights row-major, then its biases, in layer order) from the
/// activations of a chunk and the loss gradient of each row's logit.
fn backward(acts: &[Vec<f32>], mut delta: Vec<f32>, layers: &[Layer], size: usize) -> Vec<f32> {
    let rows = delta.len();
    let mut g = vec![0.0; size];
    let mut end = size;
    for (li, (nin, nout, w, _)) in layers.iter().enumerate().rev() {
        let start = end - nin * nout - nout;
        let (gw, gb) = g[start..end].split_at_mut(nin * nout);
        end = start;
        for d in delta.chunks(*nout) {
            gb.iter_mut().zip(d).for_each(|(g, d)| *g += d);
        }
        // dW = delta^T a: delta^T is delta read column-wise.
        matmul(
            gw,
            (*nout, *nin, rows),
            &delta,
            (1, *nout as isize),
            &acts[li],
            (*nin as isize, 1),
        );
        if li > 0 {
            let mut prev = vec![0.0; rows * nin];
            matmul(
                &mut prev,
                (rows, *nin, *nout),
                &delta,
                (*nout as isize, 1),
                w,
                (*nin as isize, 1),
            );
            prev.iter_mut().zip(&acts[li]).for_each(|(d, &a)| {
                if a <= 0.0 {
                    *d = 0.0
                }
            });
            delta = prev;
        }
    }
    g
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
            base: Base::None,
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
