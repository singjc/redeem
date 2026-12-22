use anyhow::{bail, Result};
use std::cmp::Ordering;
use crate::math::Array1;

/// Compute monotone target-decoy q-values using mokapot's `(decoys + 1) / targets` estimate.
pub fn tdc(scores: &Array1<f32>, target: &Array1<bool>, desc: bool) -> Result<Array1<f32>> {
    if scores.len() != target.len() {
        bail!("scores and target must have equal lengths");
    }
    if scores.iter().any(|score| !score.is_finite()) {
        bail!("scores must be finite");
    }
    let mut indices: Vec<usize> = (0..scores.len()).collect();
    indices.sort_by(|&a, &b| {
        let order = scores[a].partial_cmp(&scores[b]).unwrap_or(Ordering::Equal);
        if desc { order.reverse() } else { order }
    });
    let mut fdr = vec![0.0; indices.len()];
    let mut targets = 0usize;
    let mut decoys = 0usize;
    for (rank, &idx) in indices.iter().enumerate() {
        if target[idx] { targets += 1; } else { decoys += 1; }
        fdr[rank] = (decoys + 1) as f32 / targets.max(1) as f32;
    }
    let mut min_q = f32::INFINITY;
    for value in fdr.iter_mut().rev() {
        min_q = min_q.min(*value);
        *value = min_q;
    }
    let mut result = vec![0.0; scores.len()];
    for (rank, &idx) in indices.iter().enumerate() { result[idx] = fdr[rank]; }
    Ok(Array1::from_vec(result))
}
