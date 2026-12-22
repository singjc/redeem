use anyhow::{Context, Result};

pub fn parse_ms2_matrix(text: &str) -> Result<Vec<Vec<f32>>> {
    text.lines().filter(|line| !line.trim().is_empty()).map(|line| {
        line.split_whitespace().map(|v| v.parse::<f32>().context("invalid MS2 matrix value")).collect()
    }).collect()
}
