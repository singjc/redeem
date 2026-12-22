use crate::math::Array1;
use anyhow::{bail, Result};

pub fn tdc(scores: &Array1<f32>, target: &Array1<bool>, desc: bool) -> Result<Array1<f32>> {
    if scores.len() != target.len() {
        bail!("scores and target must have equal lengths");
    }
    if scores.iter().any(|score| !score.is_finite()) {
        bail!("scores must be finite");
    }
    let mut indices: Vec<usize> = (0..scores.len()).collect();
    indices.sort_by(|&a, &b| {
        let order = scores[a].total_cmp(&scores[b]);
        if desc {
            order.reverse()
        } else {
            order
        }
    });
    let mut q_sorted = vec![0.0; indices.len()];
    let mut pos = 0;
    let mut targets = 0usize;
    let mut decoys = 0usize;
    while pos < indices.len() {
        let score = scores[indices[pos]];
        let mut end = pos + 1;
        while end < indices.len() && scores[indices[end]] == score {
            end += 1;
        }
        for &idx in &indices[pos..end] {
            if target[idx] {
                targets += 1;
            } else {
                decoys += 1;
            }
        }
        let fdr = (decoys + 1) as f32 / targets.max(1) as f32;
        for value in &mut q_sorted[pos..end] {
            *value = fdr;
        }
        pos = end;
    }
    let mut min_q = f32::INFINITY;
    for value in q_sorted.iter_mut().rev() {
        min_q = min_q.min(*value);
        *value = min_q;
    }
    let mut result = vec![0.0; scores.len()];
    for (rank, &idx) in indices.iter().enumerate() {
        result[idx] = q_sorted[rank];
    }
    Ok(Array1::from_vec(result))
}
