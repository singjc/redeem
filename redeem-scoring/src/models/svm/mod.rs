//! The rescorer's L2-SVM behind the `learn` interface: a fit normalises its own training rows
//! with the rescorer's standard-deviation rule (the rescorer itself normalises over the whole
//! PIN), trains the SVM on them, and keeps the weights in raw feature space, so a model scores
//! unnormalised rows and warm-starts any later fit. The solver is in [`solver`].

pub mod solver;

use crate::learn::learner::{FitError, Learner, RowsView, TrainView};
use crate::learn::train::Sample;

use crate::memory::normalize::{norm_of, raw_weights, Norm};
use crate::models::svm::solver::{mfn_from, Examples, MfnOpts, Rows, GRAM_BYTES};
use crate::percolator::cv::TASK_BYTES_PER_EXAMPLE;

/// The linear L2-SVM with its solver options and the costs of positives and negatives.
pub struct Svm {
    pub opts: MfnOpts,
    pub cpos: f64,
    pub cneg: f64,
}

/// A fitted SVM: the raw-space weights of the features, then the bias.
#[derive(Clone, Debug)]
pub struct SvmModel {
    pub w: Vec<f64>,
}

/// The normalised training matrix of the `n` rows of `x`: each row's normalised features, then
/// the bias column of ones, as the rescorer lays out its training rows.
fn dense_rows(x: &[f32], n: usize, nf: usize, norm: &Norm) -> Rows {
    let ncols = nf + 1;
    let mut data = Vec::with_capacity(n * ncols);
    for i in 0..n {
        let row = &x[i * nf..(i + 1) * nf];
        for ((&v, &m), &sd) in row.iter().zip(&norm.mean).zip(&norm.inv_sd) {
            data.push((f64::from(v) - m) * sd);
        }
        data.push(1.0);
    }
    Rows::from_dense(data, n, ncols)
}

/// The weights in `norm`'s normalised space whose raw-space form is `raw`: the inverse of
/// [`raw_weights`].
fn normalised_weights(norm: &Norm, raw: &[f64]) -> Vec<f64> {
    let nf = norm.mean.len();
    let mut out = Vec::with_capacity(nf + 1);
    let mut sum = 0.0;
    for ((&r, &sd), &m) in raw.iter().zip(&norm.inv_sd).zip(&norm.mean) {
        sum += m * r;
        out.push(r / sd);
    }
    out.push(raw[nf] + sum);
    out
}

/// The raw-space score of `row` under the weights `w` (features, then bias).
fn raw_dot(w: &[f64], row: &[f32]) -> f64 {
    let nf = w.len() - 1;
    let mut s = w[nf];
    for (&x, &wj) in row.iter().zip(&w[..nf]) {
        s += f64::from(x) * wj;
    }
    s
}

impl Learner for Svm {
    type Model = SvmModel;

    fn name(&self) -> &'static str {
        "svm"
    }

    /// Normalises the view's rows, fails when they are single-class, and trains the SVM from
    /// zero or from the warm model's weights carried into this fit's normalised space.
    fn fit<S: Sample>(
        &self,
        view: &TrainView<'_, S>,
        warm: Option<&SvmModel>,
        _seed: u64,
    ) -> Result<SvmModel, FitError> {
        let nf = view.nf();
        if nf == 0 {
            return Err(FitError::Learner(
                "the SVM needs at least one feature".to_string(),
            ));
        }
        let mut x = Vec::new();
        let mut pos_idx = Vec::new();
        let mut neg_idx = Vec::new();
        let mut n = 0usize;
        view.for_each(|row, label, _| {
            x.extend_from_slice(row);
            if label {
                pos_idx.push(n);
            } else {
                neg_idx.push(n);
            }
            n += 1;
        });
        let pos = pos_idx.len();
        if pos == 0 || pos == n {
            return Err(FitError::SingleClass { pos, n });
        }
        if let Some(w) = warm {
            if w.w.len() != nf + 1 {
                return Err(FitError::Learner(format!(
                    "warm SVM has {} weights for {} features",
                    w.w.len(),
                    nf
                )));
            }
        }
        let norm = norm_of(n, nf, |f| f(&x));
        let rows = dense_rows(&x, n, nf, &norm);
        drop(x);
        let ex = Examples::from_lists(&pos_idx, &neg_idx);
        let start = warm.map(|w| normalised_weights(&norm, &w.w));
        let w_norm = mfn_from(
            &rows,
            &ex,
            self.cpos,
            self.cneg,
            &self.opts,
            start.as_deref(),
            None,
        );
        Ok(SvmModel {
            w: raw_weights(&norm, &w_norm),
        })
    }

    fn score(&self, model: &SvmModel, rows: &RowsView<'_>, out: &mut [f32]) {
        for (k, o) in out.iter_mut().enumerate().take(rows.len()) {
            let row = rows.row(k);
            debug_assert_eq!(
                row.len() + 1,
                model.w.len(),
                "SVM model and row widths differ"
            );
            *o = raw_dot(&model.w, row) as f32;
        }
    }

    /// The fit's peak: the raw f32 copy of its rows and the f64 normalised copy that build the
    /// training matrix, the matrix itself, the solver's per-example arrays and its Gram scratch.
    /// The rescorer's own fit records count the last two only, since its matrix is shared by
    /// every fit of an iteration.
    fn data_bytes(&self, rows: usize, nf: usize) -> u64 {
        let copies = rows as u64 * (nf * 4 + (nf + 1) * 8) as u64;
        copies
            + Rows::bytes_for(rows, nf)
            + rows as u64 * TASK_BYTES_PER_EXAMPLE
            + GRAM_BYTES as u64
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::svm::solver::l2_svm_mfn;

    const NF: usize = 3;

    struct Flat {
        x: Vec<f32>,
        label: Vec<bool>,
    }

    impl Sample for Flat {
        fn len(&self) -> usize {
            self.label.len()
        }
        fn nf(&self) -> usize {
            NF
        }
        fn row(&self, i: usize) -> &[f32] {
            &self.x[i * NF..(i + 1) * NF]
        }
        fn unit(&self, i: usize) -> u64 {
            i as u64
        }
        fn is_target(&self, i: usize) -> bool {
            self.label[i]
        }
        fn group(&self, i: usize) -> u32 {
            i as u32
        }
    }

    fn lcg(state: &mut u64) -> f64 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*state >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }

    /// 60 rows, targets on even rows shifted up in the first two features; raw features on
    /// different scales and offsets so the normalisation matters.
    fn separable() -> Flat {
        let mut s = 11u64;
        let mut x = Vec::new();
        let mut label = Vec::new();
        for i in 0..60 {
            let t = i % 2 == 0;
            let c = if t { 1.5 } else { -1.5 };
            x.push((10.0 + 4.0 * (c + lcg(&mut s) - 0.5)) as f32);
            x.push((c + lcg(&mut s) - 0.5) as f32 * 0.1);
            x.push((lcg(&mut s) * 2.0 - 1.0) as f32 + 3.0);
            label.push(t);
        }
        Flat { x, label }
    }

    fn svm() -> Svm {
        Svm {
            opts: MfnOpts::default(),
            cpos: 1.0,
            cneg: 2.0,
        }
    }

    fn names() -> Vec<String> {
        (1..=NF).map(|j| format!("f{j}")).collect()
    }

    fn bits(v: &[f64]) -> Vec<u64> {
        v.iter().map(|w| w.to_bits()).collect()
    }

    #[test]
    fn adapter_equals_direct_mfn() {
        let s = separable();
        let n = s.label.len();
        let names = names();
        let fold_of = vec![0usize; n];
        let view = TrainView::new(&s, &fold_of, 1, None, &names);
        let got = svm().fit(&view, None, 0).unwrap();

        let mut mean = vec![0.0f64; NF];
        for row in s.x.chunks(NF) {
            for (m, &v) in mean.iter_mut().zip(row) {
                *m += f64::from(v);
            }
        }
        for m in mean.iter_mut() {
            *m /= n as f64;
        }
        let mut ss = [0.0f64; NF];
        for row in s.x.chunks(NF) {
            for ((q, &m), &v) in ss.iter_mut().zip(&mean).zip(row) {
                let d = f64::from(v) - m;
                *q += d * d;
            }
        }
        let inv_sd: Vec<f64> = ss.iter().map(|&q| 1.0 / (q / n as f64).sqrt()).collect();
        let norm = Norm { mean, inv_sd };
        let mut data = Vec::new();
        for row in s.x.chunks(NF) {
            for ((&v, &m), &sd) in row.iter().zip(&norm.mean).zip(&norm.inv_sd) {
                data.push((f64::from(v) - m) * sd);
            }
            data.push(1.0);
        }
        let x = Rows::from_dense(data, n, NF + 1);
        let pos: Vec<usize> = (0..n).filter(|&i| s.label[i]).collect();
        let neg: Vec<usize> = (0..n).filter(|&i| !s.label[i]).collect();
        let w = l2_svm_mfn(&x, &pos, &neg, 1.0, 2.0, &MfnOpts::default());
        let want = raw_weights(&norm, &w);

        assert_eq!(got.w.len(), NF + 1);
        assert_eq!(bits(&got.w), bits(&want));
        assert!(got.w[0] > 0.0);
    }

    #[test]
    fn single_class_fails() {
        let mut s = separable();
        let n = s.label.len();
        s.label = vec![true; n];
        let names = names();
        let fold_of = vec![0usize; n];
        let view = TrainView::new(&s, &fold_of, 1, None, &names);
        let got = svm().fit(&view, None, 0).map(|_| ());
        assert_eq!(got, Err(FitError::SingleClass { pos: n, n }));
    }

    #[test]
    fn warm_start_from_own_solution_is_stable() {
        let s = separable();
        let n = s.label.len();
        let names = names();
        let fold_of = vec![0usize; n];
        let view = TrainView::new(&s, &fold_of, 1, None, &names);
        let learner = svm();
        let cold = learner.fit(&view, None, 0).unwrap();
        let warm = learner.fit(&view, Some(&cold), 0).unwrap();
        let scale = cold.w.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        assert!(scale > 0.0);
        for (a, b) in cold.w.iter().zip(&warm.w) {
            assert!((a - b).abs() / scale <= 1e-9, "{a} vs {b}");
        }
    }

    #[test]
    fn warm_start_inverts_raw_weights() {
        let norm = Norm {
            mean: vec![1.5, -2.0, 0.25],
            inv_sd: vec![0.5, 4.0, 1.0],
        };
        let w = vec![0.75, -1.25, 2.0, 0.5];
        let back = normalised_weights(&norm, &raw_weights(&norm, &w));
        for (a, b) in w.iter().zip(&back) {
            assert!((a - b).abs() <= 1e-12, "{a} vs {b}");
        }
    }

    #[test]
    fn score_is_raw_dot() {
        let s = separable();
        let model = SvmModel {
            w: vec![0.5, -2.0, 0.125, 0.75],
        };
        let rows: Vec<&[f32]> = s.x.chunks(NF).collect();
        let view = RowsView::Refs { rows: &rows };
        let mut out = vec![0.0f32; rows.len()];
        svm().score(&model, &view, &mut out);
        for (row, &o) in rows.iter().zip(&out) {
            let mut want = model.w[NF];
            for (&v, &w) in row.iter().zip(&model.w[..NF]) {
                want += f64::from(v) * w;
            }
            assert_eq!(o.to_bits(), (want as f32).to_bits());
        }
    }

    #[test]
    fn data_bytes_counts_matrix_and_solver_arrays() {
        assert_eq!(
            svm().data_bytes(100, NF),
            100 * (NF * 4 + (NF + 1) * 8) as u64
                + Rows::bytes_for(100, NF)
                + 100 * TASK_BYTES_PER_EXAMPLE
                + GRAM_BYTES as u64
        );
    }
}
