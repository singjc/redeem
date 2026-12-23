use serde::{Deserialize, Serialize};
use std::str::FromStr;

/// Linear SVM settings, the only scoring model. Missing fields take the defaults, so older
/// configs (including ones that named GBDT/XGBoost under `model_type`) load as the default SVM.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ModelConfig {
    pub c_pos: f32,
    pub c_neg: f32,
    pub tol: f32,
    pub max_epochs: usize,
}

impl Default for ModelConfig {
    fn default() -> Self {
        Self {
            c_pos: 1.0,
            c_neg: 1.0,
            tol: 1e-4,
            max_epochs: 200,
        }
    }
}

impl FromStr for ModelConfig {
    type Err = String;
    fn from_str(value: &str) -> Result<Self, Self::Err> {
        if value.eq_ignore_ascii_case("svm") {
            Ok(Self::default())
        } else {
            Err(format!("unknown model: {value}"))
        }
    }
}
