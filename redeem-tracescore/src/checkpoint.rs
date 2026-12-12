//! Checkpoint metadata and persistence hooks.

use anyhow::Result;
use std::path::Path;

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct CheckpointMetadata {
    pub model_dim: usize,
    pub embedding_dim: usize,
    pub scalar_dim: usize,
    pub run_dim: usize,
}
pub fn write_metadata(path: impl AsRef<Path>, metadata: &CheckpointMetadata) -> Result<()> {
    std::fs::write(path, serde_json::to_vec_pretty(metadata)?)?;
    Ok(())
}
