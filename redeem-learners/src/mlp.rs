//! A multilayer perceptron learner on candle (CPU).

use candle_core::{DType, Device, Tensor};
use candle_nn::{AdamW, Optimizer, ParamsAdamW, VarBuilder, VarMap};
use redeem_scoring::learn::learner::{FitError, Learner, RowsView, TrainView};
use redeem_scoring::learn::train::Sample;

#[derive(Debug, Clone, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Mlp {
    pub hidden: Vec<usize>,
    pub epochs: usize,
    pub batch_size: usize,
    pub learning_rate: f64,
    pub weight_decay: f64,
}
impl Default for Mlp {
    fn default() -> Self {
        Self {
            hidden: vec![32, 16],
            epochs: 20,
            batch_size: 512,
            learning_rate: 1e-3,
            weight_decay: 1e-4,
        }
    }
}

#[derive(Debug, Clone)]
pub struct MlpModel {
    pub layers: Vec<(usize, usize, Vec<f32>, Vec<f32>)>,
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
fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

impl Learner for Mlp {
    type Model = MlpModel;
    fn name(&self) -> &'static str {
        "mlp"
    }
    fn fit<S: Sample>(
        &self,
        view: &TrainView<'_, S>,
        _warm: Option<&MlpModel>,
        seed: u64,
    ) -> Result<MlpModel, FitError> {
        let nf = view.nf();
        let mut rows = Vec::new();
        let mut labels: Vec<f32> = Vec::new();
        view.for_each(|row, target, _| {
            rows.push(row.to_vec());
            labels.push(if target { 1.0 } else { 0.0 });
        });
        let np = labels.iter().filter(|&&x| x > 0.5).count();
        let nn = labels.len() - np;
        if np == 0 || nn == 0 {
            return Err(FitError::SingleClass {
                pos: np,
                n: labels.len(),
            });
        }
        let trained = || -> candle_core::Result<MlpModel> {
            let mut mean = vec![0.0f32; nf];
            for row in &rows {
                for (m, &x) in mean.iter_mut().zip(row) {
                    *m += x;
                }
            }
            for m in &mut mean {
                *m /= rows.len() as f32;
            }
            let mut sd = vec![0.0f32; nf];
            for row in &rows {
                for ((s, &x), &m) in sd.iter_mut().zip(row).zip(&mean) {
                    let d = x - m;
                    *s += d * d;
                }
            }
            for s in &mut sd {
                *s = (*s / rows.len() as f32).sqrt();
                if *s == 0.0 {
                    *s = 1.0;
                }
            }
            let mut dims = vec![nf];
            dims.extend(self.hidden.iter().copied().filter(|&x| x > 0));
            dims.push(1);
            let device = Device::Cpu;
            let mut vm = VarMap::new();
            let vb = VarBuilder::from_varmap(&vm, DType::F32, &device);
            for l in 0..dims.len() - 1 {
                let fan = dims[l] as f32;
                let scale = (2.0 / fan).sqrt();
                let _w = vb.get((dims[l + 1], dims[l]), &format!("l{l}.w"))?;
                let _b = vb.get(dims[l + 1], &format!("l{l}.b"))?;
                let wv: Vec<f32> = (0..dims[l + 1] * dims[l])
                    .map(|i| uniform(seed ^ ((l as u64) << 32), i) * scale)
                    .collect();
                vm.set_one(
                    format!("l{l}.w"),
                    &Tensor::from_vec(wv, (dims[l + 1], dims[l]), &device)?,
                )?;
                vm.set_one(
                    format!("l{l}.b"),
                    &Tensor::zeros(dims[l + 1], DType::F32, &device)?,
                )?;
            }
            let mut opt = AdamW::new(
                vm.all_vars(),
                ParamsAdamW {
                    lr: self.learning_rate,
                    weight_decay: self.weight_decay,
                    ..Default::default()
                },
            )?;
            let mut order: Vec<usize> = (0..rows.len()).collect();
            let pos_weight = nn as f32 / np as f32;
            let batch_size = self.batch_size.max(1);
            for epoch in 0..self.epochs {
                order.sort_by_key(|&i| mix(seed ^ ((epoch as u64) << 32) ^ i as u64));
                for batch in order.chunks(batch_size) {
                    let mut x = Vec::with_capacity(batch.len() * nf);
                    let mut y = Vec::with_capacity(batch.len());
                    let mut weights = Vec::with_capacity(batch.len());
                    for &i in batch {
                        for j in 0..nf {
                            x.push((rows[i][j] - mean[j]) / sd[j]);
                        }
                        y.push(labels[i]);
                        weights.push(if labels[i] > 0.5 { pos_weight } else { 1.0 });
                    }
                    let input = Tensor::from_vec(x, (batch.len(), nf), &device)?;
                    let target = Tensor::from_vec(y, batch.len(), &device)?;
                    let weight = Tensor::from_vec(weights, batch.len(), &device)?;
                    let mut z = input;
                    for l in 0..dims.len() - 1 {
                        let w = vm.data().lock().unwrap()[&format!("l{l}.w")]
                            .as_tensor()
                            .clone();
                        let b = vm.data().lock().unwrap()[&format!("l{l}.b")]
                            .as_tensor()
                            .clone();
                        z = z.matmul(&w.t()?)?.broadcast_add(&b)?;
                        if l + 1 < dims.len() - 1 {
                            z = z.relu()?;
                        }
                    }
                    let logits = z.reshape(batch.len())?;
                    let abs = logits.abs()?;
                    let zero = Tensor::zeros(batch.len(), DType::F32, &device)?;
                    let one = Tensor::ones(batch.len(), DType::F32, &device)?;
                    let stable = logits.maximum(&zero)? - (&logits * &target)?
                        + (abs.neg()?.exp()? + &one)?.log()?;
                    let loss = (stable * weight)?.mean_all()?;
                    opt.backward_step(&loss)?;
                }
            }
            let mut layers = Vec::new();
            let data = vm.data().lock().unwrap();
            for l in 0..dims.len() - 1 {
                layers.push((
                    dims[l],
                    dims[l + 1],
                    data[&format!("l{l}.w")]
                        .as_tensor()
                        .flatten_all()?
                        .to_vec1()?,
                    data[&format!("l{l}.b")].as_tensor().to_vec1()?,
                ));
            }
            Ok(MlpModel { layers, mean, sd })
        };
        trained().map_err(|error| FitError::Learner(error.to_string()))
    }
    fn score(&self, model: &MlpModel, rows: &RowsView<'_>, out: &mut [f32]) {
        for (i, o) in out.iter_mut().enumerate().take(rows.len()) {
            let mut a: Vec<f32> = rows
                .row(i)
                .iter()
                .enumerate()
                .map(|(j, &x)| (x - model.mean[j]) / model.sd[j])
                .collect();
            for (li, &(nin, nout, ref w, ref b)) in model.layers.iter().enumerate() {
                let mut z = vec![0.0; nout];
                for j in 0..nout {
                    z[j] = b[j] + (0..nin).map(|k| w[j * nin + k] * a[k]).sum::<f32>();
                }
                if li + 1 < model.layers.len() {
                    for x in &mut z {
                        *x = x.max(0.0);
                    }
                }
                a = z;
            }
            *o = sigmoid(a[0]);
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
