//! A multilayer perceptron learner on candle (CPU).

use redeem_scoring::learn::learner::{FitError, Learner, RowsView, TrainView};
use redeem_scoring::learn::train::Sample;

/// MLP hyperparameters.
#[derive(Debug, Clone, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Mlp {
    /// Hidden layer widths.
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

/// A fitted MLP.
#[derive(Debug, Clone)]
pub struct MlpModel {}

impl Learner for Mlp {
    type Model = MlpModel;
    fn name(&self) -> &'static str {
        "mlp"
    }
    fn fit<S: Sample>(
        &self,
        _view: &TrainView<'_, S>,
        _warm: Option<&MlpModel>,
        _seed: u64,
    ) -> Result<MlpModel, FitError> {
        Err(FitError::Learner("mlp: not implemented".into()))
    }
    fn score(&self, _model: &MlpModel, _rows: &RowsView<'_>, _out: &mut [f32]) {}
}
