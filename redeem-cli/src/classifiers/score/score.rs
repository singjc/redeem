use anyhow::{Context, Result};
use redeem_scoring::{MemLimit, Sizing};
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ScoreConfig {
    pub model: serde_json::Value,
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
            model: serde_json::json!({}),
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
pub fn score_pin<P: AsRef<Path>>(pin: P, config: &ScoreConfig) -> Result<ScoreResult> {
    let dir = std::env::temp_dir().join(format!("redeem-score-{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    let target = dir.join("target.psms");
    let decoy = dir.join("decoy.psms");
    let args = vec![
        "--seed".into(),
        config.seed.to_string(),
        "--results-psms".into(),
        target.to_string_lossy().into_owned(),
        "--decoy-results-psms".into(),
        decoy.to_string_lossy().into_owned(),
        "--only-psms".into(),
        "-Y".into(),
        pin.as_ref().to_string_lossy().into_owned(),
    ];
    redeem_scoring::run(
        &args,
        MemLimit {
            bytes: 1 << 30,
            spill_dir: dir.clone(),
            sizing: Sizing::Fixed,
        },
    )
    .map_err(anyhow::Error::msg)?;
    let mut predictions = Vec::new();
    let mut qvalues = Vec::new();
    for path in [target, decoy] {
        let text = std::fs::read_to_string(path)?;
        for line in text.lines().skip(1) {
            let c: Vec<_> = line.split('\t').collect();
            if c.len() >= 3 {
                predictions.push(c[1].parse().unwrap_or(0.0));
                qvalues.push(c[2].parse().unwrap_or(1.0));
            }
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
    Ok(ScoreResult {
        peps: qvalues.clone(),
        predictions,
        qvalues,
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
