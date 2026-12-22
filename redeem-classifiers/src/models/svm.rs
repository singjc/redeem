//! SVM classifier adapter (feature-gated).
//!
//! Wraps the `light-svm` crate to provide a `ClassifierModel` implementation
//! with optional Platt calibration for probability estimates.
use light_svm::{
    calibration::PlattCalibrator,
    data::{CsrMatrix, DenseMatrix as LightDenseMatrix},
    svc::{ClassStrategy, DecisionScores, LinearSVC},
};

use crate::config::ModelConfig;
use crate::math::Array2;
use crate::models::classifier_trait::ClassifierModel;

pub struct SVMClassifier {
    params: ModelConfig,
    model: Option<LinearSVC>,
    calibrator: Option<PlattCalibrator>,
    n_features: Option<usize>,
}

impl SVMClassifier {
    pub fn new(params: ModelConfig) -> Self {
        Self {
            params,
            model: None,
            calibrator: None,
            n_features: None,
        }
    }

    fn build_model(&self) -> LinearSVC {
        let mut params = light_svm::SvmParams::builder()
            .solver(light_svm::solver::Solver::Dcd)
            .tol(self.params.tol)
            .max_epochs(self.params.max_epochs)
            .fit_intercept(true)
            .penalize_intercept(false)
            .projection(false)
            .build();
        params.c_neg = Some(self.params.c_neg);
        params.c_pos = Some(self.params.c_pos);

        LinearSVC::builder()
            .class_strategy(ClassStrategy::Binary)
            .params(params)
            .build()
    }

    fn dense_rows(x: &Array2<f32>) -> Vec<Vec<f32>> {
        (0..x.nrows())
            .map(|row| x.row_slice(row).to_vec())
            .collect()
    }

    fn collect_scores(model: &LinearSVC, csr: &CsrMatrix) -> Vec<f32> {
        match model.decision_function(csr) {
            DecisionScores::Binary { scores, .. } => scores,
            _ => panic!("Binary strategy expected for SVMClassifier"),
        }
    }

    fn decision_scores(&self, x: &Array2<f32>) -> Vec<f32> {
        let model = self.model.as_ref().expect("SVM model not trained");
        let rows = Self::dense_rows(x);
        let csr = CsrMatrix::from_dense(&rows, 0.0);
        Self::collect_scores(model, &csr)
    }
}

impl SVMClassifier {
    pub fn fit(
        &mut self,
        x: &Array2<f32>,
        y: &[i32],
        _x_eval: Option<&Array2<f32>>,
        _y_eval: Option<&[i32]>,
    ) {
        let labels: Vec<i32> = y.iter().map(|&val| if val == 1 { 1 } else { -1 }).collect();
        self.n_features = Some(x.ncols());
        let dense_rows = Self::dense_rows(x);
        let dense_matrix = LightDenseMatrix::from_vec_rows(&dense_rows);

        let mut model = self.build_model();
        model.fit_dense(&dense_matrix, &labels);

        self.model = Some(model);
        self.calibrator = None;
    }

    pub fn predict(&self, x: &Array2<f32>) -> Vec<f32> {
        self.decision_scores(x)
            .into_iter()
            .map(|score| if score >= 0.0 { 1.0 } else { 0.0 })
            .collect()
    }

    pub fn predict_proba(&mut self, x: &Array2<f32>) -> Vec<f32> {
        // Return raw decision scores; semi-supervised ranking should be based
        // on margins rather than calibrated probabilities.
        self.decision_scores(x)
    }
}

impl ClassifierModel for SVMClassifier {
    fn fit(
        &mut self,
        x: &Array2<f32>,
        y: &[i32],
        x_eval: Option<&Array2<f32>>,
        y_eval: Option<&[i32]>,
    ) {
        SVMClassifier::fit(self, x, y, x_eval, y_eval)
    }

    fn predict(&self, x: &Array2<f32>) -> Vec<f32> {
        SVMClassifier::predict(self, x)
    }

    fn predict_proba(&mut self, x: &Array2<f32>) -> Vec<f32> {
        SVMClassifier::predict_proba(self, x)
    }

    fn clone_box(&self) -> Box<dyn ClassifierModel> {
        Box::new(SVMClassifier::new(self.params.clone()))
    }

    fn feature_weights(&self) -> Option<Vec<f32>> {
        let model = self.model.as_ref()?;
        let n_features = self.n_features?;
        if n_features == 0 {
            return None;
        }

        let mut basis: Vec<Vec<f32>> = Vec::with_capacity(n_features + 1);
        basis.push(vec![0.0; n_features]);
        for idx in 0..n_features {
            let mut row = vec![0.0; n_features];
            row[idx] = 1.0;
            basis.push(row);
        }

        let csr = CsrMatrix::from_dense(&basis, 0.0);
        let scores = Self::collect_scores(model, &csr);
        if scores.len() != n_features + 1 {
            return None;
        }

        let bias = scores[0];
        let weights = scores[1..]
            .iter()
            .map(|score| score - bias)
            .collect::<Vec<f32>>();
        Some(weights)
    }
}

