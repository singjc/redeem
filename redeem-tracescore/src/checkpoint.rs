//! Checkpoints: `model.safetensors` plus `model.json` (architecture and normalisation).

use anyhow::{Context, Result};
use candle_nn::{VarBuilder, VarMap};
use std::path::Path;

use crate::config::ModelConfig;
use crate::model::{TraceScoreModel, DTYPE};

pub fn save(dir: &Path, varmap: &VarMap, cfg: &ModelConfig) -> Result<()> {
    std::fs::create_dir_all(dir)?;
    varmap.save(dir.join("model.safetensors"))?;
    std::fs::write(dir.join("model.json"), serde_json::to_vec_pretty(cfg)?)?;
    Ok(())
}

/// Loads a checkpoint onto `device`. Returns the varmap too (the exporter reads its tensors).
pub fn load(dir: &Path, device: &candle_core::Device) -> Result<(TraceScoreModel, VarMap)> {
    let cfg: ModelConfig = serde_json::from_slice(
        &std::fs::read(dir.join("model.json"))
            .with_context(|| format!("read {}/model.json", dir.display()))?,
    )?;
    let mut varmap = VarMap::new();
    let vb = VarBuilder::from_varmap(&varmap, DTYPE, device);
    let model = TraceScoreModel::new(cfg, vb)?;
    varmap.load(dir.join("model.safetensors"))?;
    Ok((model, varmap))
}
