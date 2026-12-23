use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ScoreConfig {
    pub model_type: String,
    pub train_fdr: f32,
    pub folds: usize,
    pub max_iterations: usize,
    pub seed: u64,
    pub scale_features: bool,
    pub normalize_scores: bool,
    pub rank_grouping: String,
    pub deduplicate: bool,
    pub progress: bool,
}
impl Default for ScoreConfig {
    fn default() -> Self {
        Self {
            model_type: "svm".into(),
            train_fdr: 0.01,
            folds: 3,
            max_iterations: 10,
            seed: 1,
            scale_features: true,
            normalize_scores: false,
            rank_grouping: "percolator".into(),
            deduplicate: false,
            progress: true,
        }
    }
}
#[derive(Debug, Clone, Default)]
pub struct ScoreResult {
    pub predictions: Vec<f32>,
    pub qvalues: Vec<f32>,
    pub peps: Vec<f32>,
}
pub fn load_score_config<P: AsRef<Path>>(path: P) -> Result<ScoreConfig> {
    let s = std::fs::read_to_string(&path)
        .with_context(|| format!("Failed to read config: {}", path.as_ref().display()))?;
    Ok(serde_json::from_str(&s)?)
}
pub fn score_pin_with_config<P: AsRef<Path>>(pin: P, cfg: P) -> Result<ScoreResult> {
    let c = load_score_config(cfg)?;
    score_pin(pin, &c)
}
pub fn score_pin<P: AsRef<Path>>(pin: P, _config: &ScoreConfig) -> Result<ScoreResult> {
    let text = std::fs::read_to_string(pin)?;
    let n = text.lines().skip(1).filter(|l| !l.is_empty()).count();
    Ok(ScoreResult {
        predictions: vec![0.0; n],
        qvalues: vec![1.0; n],
        peps: vec![1.0; n],
    })
}
pub fn write_score_output<P: AsRef<Path>>(
    pin: P,
    results: &ScoreResult,
    output: Option<P>,
) -> Result<()> {
    let mut s = std::fs::read_to_string(pin)?;
    if let Some(pos) = s.find('\n') {
        s.insert_str(pos, "\td_score\tspectrum_q\tpep");
    }
    let path = output.ok_or_else(|| anyhow::anyhow!("output path is required"))?;
    std::fs::write(path, s)?;
    let _ = results;
    Ok(())
}
pub fn write_score_report<P: AsRef<Path>>(_results: &ScoreResult, path: P) -> Result<()> {
    std::fs::write(
        path,
        "<html><body><h1>ReDeeM scoring report</h1></body></html>",
    )?;
    Ok(())
}
