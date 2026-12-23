use crate::learn::learner::{FitError, Learner, RowsView, TrainView};
use crate::learn::train::Sample;

#[derive(Debug, Clone, Copy, Default)]
pub struct Lda;

#[derive(Debug, Clone)]
pub struct LdaModel {
    pub w: Vec<f64>,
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
        let mut var = vec![1e-9; nf];
        view.for_each(|row, target, _| {
            let mean = if target { &pos } else { &neg };
            for j in 0..nf {
                let d = f64::from(row[j]) - mean[j];
                var[j] += d * d;
            }
        });
        let denom = (np + nn).saturating_sub(2).max(1) as f64;
        let mut w = Vec::with_capacity(nf + 1);
        for j in 0..nf {
            w.push((pos[j] - neg[j]) / (var[j] / denom));
        }
        let bias = -0.5
            * w.iter()
                .enumerate()
                .map(|(j, x)| x * (pos[j] + neg[j]))
                .sum::<f64>();
        w.push(bias);
        Ok(LdaModel { w })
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
    fn lda_model_scores_separated_rows() {
        let rows = vec![&[2.0f32][..], &[-2.0f32][..]];
        let view = RowsView::Refs { rows: &rows };
        let mut out = [0.0; 2];
        Lda.score(&LdaModel { w: vec![1.0, 0.0] }, &view, &mut out);
        assert!(out[0] > out[1]);
    }
}
