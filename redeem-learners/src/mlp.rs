//! A multilayer perceptron learner on candle (CPU).

use candle_core::{Device, Tensor, Var};
use candle_nn::{AdamW, Optimizer, ParamsAdamW};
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
        let train = || -> candle_core::Result<Vec<Layer>> {
            let dev = Device::Cpu;
            let mut dims = vec![nf];
            dims.extend(self.hidden.iter().copied().filter(|&h| h > 0));
            dims.push(1);
            // The warm model's weights, or He-uniform weights from the seed and zero biases.
            let mut params = Vec::new();
            for (l, d) in dims.windows(2).enumerate() {
                let (w, b) = match warm {
                    Some(m) => (m.layers[l].2.clone(), m.layers[l].3.clone()),
                    None => {
                        let scale = (6.0 / d[0] as f32).sqrt();
                        let w = (0..d[0] * d[1])
                            .map(|i| uniform(seed ^ ((l as u64) << 32), i) * scale)
                            .collect();
                        (w, vec![0.0; d[1]])
                    }
                };
                params.push(Var::from_tensor(&Tensor::from_vec(w, (d[1], d[0]), &dev)?)?);
                params.push(Var::from_tensor(&Tensor::from_vec(b, d[1], &dev)?)?);
            }
            let mut opt = AdamW::new(
                params.clone(),
                ParamsAdamW {
                    lr: self.learning_rate,
                    weight_decay: self.weight_decay,
                    ..Default::default()
                },
            )?;
            let mut order: Vec<usize> = (0..n).collect();
            let epochs = if warm.is_some() {
                self.warm_epochs
            } else {
                self.epochs
            };
            for epoch in 0..epochs {
                order.sort_by_key(|&i| mix(seed ^ ((epoch as u64) << 32) ^ i as u64));
                for batch in order.chunks(self.batch_size.max(1)) {
                    let b = batch.len();
                    let xb: Vec<f32> = batch
                        .iter()
                        .flat_map(|&i| x[i * nf..(i + 1) * nf].iter().copied())
                        .collect();
                    let yb: Vec<f32> = batch.iter().map(|&i| y[i]).collect();
                    let wb: Vec<f32> = yb
                        .iter()
                        .map(|&t| if t > 0.5 { pos_weight } else { 1.0 })
                        .collect();
                    let mut z = Tensor::from_vec(xb, (b, nf), &dev)?;
                    for (l, p) in params.chunks(2).enumerate() {
                        z = z
                            .matmul(&p[0].as_tensor().t()?)?
                            .broadcast_add(p[1].as_tensor())?;
                        if l + 2 < dims.len() {
                            z = z.relu()?;
                        }
                    }
                    let z = z.reshape(b)?;
                    let t = Tensor::from_vec(yb, b, &dev)?;
                    // Weighted, numerically stable BCE with logits: max(z,0) - z t + ln(1 + e^-|z|).
                    let bce = (z.relu()? - (&z * &t)?)? + (z.abs()?.neg()?.exp()? + 1.0)?.log()?;
                    let loss = (bce * Tensor::from_vec(wb, b, &dev)?)?.mean_all()?;
                    opt.backward_step(&loss)?;
                }
            }
            params
                .chunks(2)
                .zip(dims.windows(2))
                .map(|(p, d)| {
                    Ok((
                        d[0],
                        d[1],
                        p[0].as_tensor().flatten_all()?.to_vec1()?,
                        p[1].as_tensor().to_vec1()?,
                    ))
                })
                .collect()
        };
        // candle splits every matmul across all cores; these are tiny, so that is mostly
        // work-stealing overhead. One thread per fit, and the folds run in parallel instead.
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .map_err(|e| FitError::Learner(e.to_string()))?;
        let layers = pool
            .install(train)
            .map_err(|e| FitError::Learner(e.to_string()))?;
        Ok(MlpModel { layers, mean, sd })
    }
    /// The output logit: a sigmoid would saturate to 1.0 in f32 and tie the best PSMs.
    fn score(&self, model: &MlpModel, rows: &RowsView<'_>, out: &mut [f32]) {
        for (i, o) in out.iter_mut().enumerate().take(rows.len()) {
            let mut a: Vec<f32> = rows
                .row(i)
                .iter()
                .zip(model.mean.iter().zip(&model.sd))
                .map(|(&v, (&m, &s))| (v - m) / s)
                .collect();
            for (li, (nin, nout, w, b)) in model.layers.iter().enumerate() {
                a = (0..*nout)
                    .map(|j| {
                        let z = b[j]
                            + w[j * nin..(j + 1) * nin]
                                .iter()
                                .zip(&a)
                                .map(|(w, x)| w * x)
                                .sum::<f32>();
                        if li + 1 < model.layers.len() {
                            z.max(0.0)
                        } else {
                            z
                        }
                    })
                    .collect();
            }
            *o = a[0];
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
