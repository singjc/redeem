use serde::{Deserialize, Serialize};
use std::str::FromStr;

#[derive(Debug, Clone, Serialize, Deserialize)]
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
