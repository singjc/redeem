use crate::learn::learner::{FitError, Learner, RowsView, TrainView};
use crate::learn::train::Sample;

#[derive(Debug, Clone, Copy, Default)]
pub struct Lda;

#[derive(Debug, Clone)]
pub struct LdaModel {
    /// Feature weights followed by the midpoint-centering bias.
    pub w: Vec<f64>,
}

fn cholesky_solve(mut a: Vec<f64>, mut b: Vec<f64>, n: usize) -> Vec<f64> {
    for i in 0..n {
        for j in 0..=i {
            let mut s = a[i * n + j];
            for k in 0..j {
                s -= a[i * n + k] * a[j * n + k];
            }
            if i == j {
                a[i * n + i] = s.max(f64::MIN_POSITIVE).sqrt();
            } else {
                a[i * n + j] = s / a[j * n + j];
            }
        }
        for j in i + 1..n {
            a[i * n + j] = 0.0;
        }
    }
    for i in 0..n {
        let mut s = b[i];
        for k in 0..i {
            s -= a[i * n + k] * b[k];
        }
        b[i] = s / a[i * n + i];
    }
    for i in (0..n).rev() {
        let mut s = b[i];
        for k in i + 1..n {
            s -= a[k * n + i] * b[k];
        }
        b[i] = s / a[i * n + i];
    }
    b
}

impl Learner for Lda {
    type Model = LdaModel;
    fn name(&self) -> &'static str {
        "lda"
    }
    fn fit<S: Sample>(
        &self,
        view: &TrainView<'_, S>,
        _warm: Option<&Self::Model>,
        _seed: u64,
    ) -> Result<Self::Model, FitError> {
        let nf = view.nf();
        let mut pos = vec![0.0; nf];
        let mut neg = vec![0.0; nf];
        let (mut np, mut nn) = (0usize, 0usize);
        view.for_each(|row, target, _| {
            let dst = if target {
                np += 1;
                &mut pos
            } else {
                nn += 1;
                &mut neg
            };
            for (d, &x) in dst.iter_mut().zip(row) {
                *d += f64::from(x);
            }
        });
        if np == 0 || nn == 0 {
            return Err(FitError::SingleClass {
                pos: np,
                n: np + nn,
            });
        }
        for x in &mut pos {
            *x /= np as f64;
        }
        for x in &mut neg {
            *x /= nn as f64;
        }
        let mut sw = vec![0.0; nf * nf];
        view.for_each(|row, target, _| {
            let mean = if target { &pos } else { &neg };
            for i in 0..nf {
                let di = f64::from(row[i]) - mean[i];
                for j in 0..=i {
                    sw[i * nf + j] += di * (f64::from(row[j]) - mean[j]);
                }
            }
        });
        let denom = (np + nn).saturating_sub(2).max(1) as f64;
        for i in 0..nf {
            for j in 0..i {
                sw[j * nf + i] = sw[i * nf + j];
            }
        }
        for x in &mut sw {
            *x /= denom;
        }
        // A ridge relative to each feature's own variance: features span many orders of
        // magnitude (ion currents near 1e6, ratios near 1e-2), so one shared ridge would swamp
        // the small ones.
        for i in 0..nf {
            sw[i * nf + i] += 1e-9 * sw[i * nf + i] + 1e-12;
        }
        let delta: Vec<f64> = pos.iter().zip(&neg).map(|(a, b)| a - b).collect();
        let w = cholesky_solve(sw, delta, nf);
        let midpoint = pos
            .iter()
            .zip(&neg)
            .map(|(a, b)| (a + b) * 0.5)
            .collect::<Vec<_>>();
        let bias = -w.iter().zip(midpoint).map(|(a, b)| a * b).sum::<f64>();
        let mut weights = w;
        weights.push(bias);
        Ok(LdaModel { w: weights })
    }
    fn score(&self, model: &Self::Model, rows: &RowsView<'_>, out: &mut [f32]) {
        for (i, o) in out.iter_mut().enumerate().take(rows.len()) {
            let r = rows.row(i);
            *o = (model.w[r.len()]
                + r.iter()
                    .zip(&model.w)
                    .map(|(&x, &w)| f64::from(x) * w)
                    .sum::<f64>()) as f32;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn lda_uses_full_correlated_covariance() {
        let got = cholesky_solve(vec![2.0, 1.0, 1.0, 2.0], vec![1.0, 0.0], 2);
        let norm = (got[0] * got[0] + got[1] * got[1]).sqrt();
        let got = [got[0] / norm, got[1] / norm];
        let want_norm = (2.0f64 * 2.0 + 1.0).sqrt();
        let want = [2.0 / want_norm, -1.0 / want_norm];
        assert!((got[0] - want[0]).abs() < 1e-9);
        assert!((got[1] - want[1]).abs() < 1e-9);
        assert!(got[1].abs() > 1e-3);
    }
    #[test]
    fn lda_model_scores_separated_rows() {
        let rows = vec![&[2.0f32][..], &[-2.0f32][..]];
        let view = RowsView::Refs { rows: &rows };
        let mut out = [0.0; 2];
        Lda.score(&LdaModel { w: vec![1.0, 0.0] }, &view, &mut out);
        assert!(out[0] > out[1]);
    }
    struct Data(Vec<Vec<f32>>, Vec<bool>);
    impl Sample for Data {
        fn len(&self) -> usize {
            self.0.len()
        }
        fn nf(&self) -> usize {
            2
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
    fn a_large_feature_does_not_swamp_a_small_one() {
        // A separating feature near 1e-2 next to pure noise near 1e6, like an ion ratio next
        // to an ion current: the small feature must still carry the score.
        let rows: Vec<Vec<f32>> = (0..400)
            .map(|i| {
                let t = i % 2 == 0;
                let small = if t { 0.02 } else { 0.0 } + 0.005 * ((i * 7 % 13) as f32 / 13.0);
                vec![small, 1e6 * ((i * 31 % 17) as f32 / 17.0)]
            })
            .collect();
        let target: Vec<bool> = (0..400).map(|i| i % 2 == 0).collect();
        let data = Data(rows, target);
        let folds = vec![1; data.len()];
        let names = vec!["small".to_string(), "large".to_string()];
        let model = Lda
            .fit(&TrainView::new(&data, &folds, 0, None, &names), None, 0)
            .unwrap();
        let refs: Vec<&[f32]> = data.0.iter().map(Vec::as_slice).collect();
        let mut out = vec![0.0; refs.len()];
        Lda.score(&model, &RowsView::Refs { rows: &refs }, &mut out);
        let min_target = (0..400)
            .filter(|i| i % 2 == 0)
            .map(|i| out[i])
            .fold(f32::MAX, f32::min);
        let max_decoy = (0..400)
            .filter(|i| i % 2 == 1)
            .map(|i| out[i])
            .fold(f32::MIN, f32::max);
        assert!(min_target > max_decoy, "{min_target} <= {max_decoy}");
    }
}
