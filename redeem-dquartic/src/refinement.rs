//! Small, allocation-friendly assignment-space refinement primitives.
//!
//! Option B keeps the raw MS2 map fixed and refines only the assignment simplex.  Every
//! row is a probability distribution over candidates plus the unassigned bucket.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RefinementConfig {
    pub steps: usize,
    pub step_size: f32,
    pub noise: f32,
    pub seed: u64,
}

impl Default for RefinementConfig {
    fn default() -> Self { Self { steps: 4, step_size: 1.0, noise: 0.0, seed: 0 } }
}

/// Project one vector onto the probability simplex, preserving deterministic tie ordering.
pub fn project_simplex(values: &mut [f32]) {
    if values.is_empty() { return; }
    let mut u = values.to_vec();
    u.sort_by(|a, b| b.total_cmp(a));
    let mut sum = 0.0;
    let mut rho = 0usize;
    for (i, &v) in u.iter().enumerate() {
        sum += v;
        if v + (1.0 - sum) / (i + 1) as f32 > 0.0 { rho = i + 1; }
    }
    let theta = (u[..rho].iter().sum::<f32>() - 1.0) / rho.max(1) as f32;
    for v in values { *v = (*v - theta).max(0.0); }
    let total: f32 = values.iter().sum();
    if total > 0.0 { for v in values { *v /= total; } }
}

/// Refine assignment probabilities from epsilon predictions.
///
/// `shares` and `eps` are row-major `[rows, classes]`. Each epsilon row is the
/// predicted mis-assigned mass for the current step. The update is constrained by
/// projecting after every step, so candidates and `unassigned` always sum to one.
pub fn refine_eps(shares: &[f32], eps: &[f32], rows: usize, classes: usize, cfg: RefinementConfig) -> Result<Vec<f32>, String> {
    if rows.checked_mul(classes) != Some(shares.len()) || eps.len() != shares.len() {
        return Err("shares and eps must have rows * classes elements".into());
    }
    if classes == 0 { return Err("classes must be non-zero".into()); }
    let mut out = shares.to_vec();
    for row in out.chunks_exact_mut(classes) { project_simplex(row); }
    let steps = cfg.steps.max(1);
    let amount = cfg.step_size / steps as f32;
    for _ in 0..steps {
        for (row, delta) in out.chunks_exact_mut(classes).zip(eps.chunks_exact(classes)) {
            for (x, &e) in row.iter_mut().zip(delta) { *x = (*x - amount * e).max(0.0); }
            project_simplex(row);
        }
    }
    Ok(out)
}

/// Deterministic control using exactly the same constrained update path.
pub fn refine_deterministic(shares: &[f32], eps: &[f32], rows: usize, classes: usize, steps: usize) -> Result<Vec<f32>, String> {
    refine_eps(shares, eps, rows, classes, RefinementConfig { steps, ..Default::default() })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn projection_is_simplex() {
        let mut x = [-1.0, 2.0, 0.5]; project_simplex(&mut x);
        assert!((x.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        assert!(x.iter().all(|v| *v >= 0.0));
    }
    #[test]
    fn refinement_preserves_rows_and_is_deterministic() {
        let x = [0.2, 0.3, 0.5, 0.7, 0.2, 0.1];
        let e = [0.1, -0.2, 0.1, -0.4, 0.2, 0.1];
        let a = refine_deterministic(&x, &e, 2, 3, 4).unwrap();
        let b = refine_deterministic(&x, &e, 2, 3, 4).unwrap();
        assert_eq!(a, b);
        for row in a.chunks(3) { assert!((row.iter().sum::<f32>() - 1.0).abs() < 1e-5); }
    }
}
