//! Constrained assignment-space refinement for the joint model (DESIGN.md option B).
//!
//! Refinement never changes the observed MS2 intensity. It only moves probability mass among
//! candidates and the final unassigned bucket, keeping every per-value assignment on the simplex.

use candle_core::{Result, Tensor};

#[derive(Debug, Clone, Copy)]
pub struct RefineConfig {
    pub steps: usize,
    /// Standard deviation of assignment-logit perturbations. Zero is the deterministic control.
    pub noise: f32,
    pub seed: u64,
}

impl Default for RefineConfig {
    fn default() -> Self { Self { steps: 4, noise: 0.0, seed: 0 } }
}

#[derive(Debug)]
pub struct RefineResult {
    /// Refined shares `[B, N, T, K+1]`, summing to one on the last axis.
    pub shares: Tensor,
    /// Per-value, per-candidate absolute movement from the initial assignment.
    pub movement: Tensor,
}

/// Refine assignment probabilities toward `target`, constrained to the probability simplex.
///
/// `initial` and `target` are either probabilities or non-normalized non-negative scores with
/// shape `[B, N, T, K+1]`. The target is approached in `steps` equal updates. With `noise == 0`
/// this is the deterministic control required by the design. Noise is generated from a fixed
/// seed and is applied to logits before each update, so repeated calls are reproducible.
pub fn refine_assignment(initial: &Tensor, target: &Tensor, cfg: RefineConfig) -> Result<RefineResult> {
    let shape = initial.dims4()?;
    if target.dims4()? != shape { candle_core::bail!("initial and target shapes differ") }
    let steps = cfg.steps.max(1);
    let mut current = simplex(initial)?;
    let goal = simplex(target)?;
    let alpha = 1.0 / steps as f64;
    let mut rng = cfg.seed;
    for _ in 0..steps {
        let mut next = current.broadcast_mul(1.0 - alpha)?.broadcast_add(&goal.broadcast_mul(alpha)?)?;
        if cfg.noise > 0.0 {
            let n = next.elem_count()?;
            let mut vals = Vec::with_capacity(n);
            for _ in 0..n {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u = ((rng >> 11) as f64) / ((1u64 << 53) as f64);
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let v = ((rng >> 11) as f64) / ((1u64 << 53) as f64);
                vals.push(((-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos() * cfg.noise as f64) as f32);
            }
            let noise = Tensor::from_vec(vals, shape, next.device())?;
            next = simplex(&(next.log()? + noise)?)?;
        }
        current = next;
    }
    let movement = (&current - &simplex(initial)?)?.abs()?;
    Ok(RefineResult { shares: current, movement })
}

/// Deterministic control: same number of refinement steps, no assignment noise.
pub fn refine_assignment_deterministic(initial: &Tensor, target: &Tensor, steps: usize) -> Result<RefineResult> {
    refine_assignment(initial, target, RefineConfig { steps, noise: 0.0, seed: 0 })
}

fn simplex(x: &Tensor) -> Result<Tensor> {
    let x = x.clamp(1e-8f32, f32::INFINITY)?;
    x.broadcast_div(&x.sum_keepdim(3)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{Device, Tensor};

    fn t(v: Vec<f32>, shape: (usize, usize, usize, usize)) -> Tensor {
        Tensor::from_vec(v, shape, &Device::Cpu).unwrap()
    }

    #[test]
    fn deterministic_refinement_preserves_simplex_and_moves_toward_target() {
        let a = t(vec![1.0, 0.0, 0.0, 0.0], (1, 1, 1, 4));
        let b = t(vec![0.0, 0.0, 1.0, 0.0], (1, 1, 1, 4));
        let r = refine_assignment_deterministic(&a, &b, 4).unwrap();
        let p = r.shares.to_vec4().unwrap()[0][0][0].clone();
        assert!((p.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        assert!(p[2] > 0.9 && p[0] < 0.1);
        assert!(r.movement.to_vec4().unwrap()[0][0][0].iter().any(|&v| v > 0.0));
    }

    #[test]
    fn seeded_noise_is_reproducible_and_changes_control() {
        let a = t(vec![0.7, 0.2, 0.1, 0.0], (1, 1, 1, 4));
        let b = t(vec![0.1, 0.1, 0.7, 0.1], (1, 1, 1, 4));
        let cfg = RefineConfig { steps: 3, noise: 0.02, seed: 9 };
        let x = refine_assignment(&a, &b, cfg).unwrap().shares.to_vec4().unwrap();
        let y = refine_assignment(&a, &b, cfg).unwrap().shares.to_vec4().unwrap();
        assert_eq!(x, y);
        let z = refine_assignment_deterministic(&a, &b, 3).unwrap().shares.to_vec4().unwrap();
        assert!((z[0][0][0][2] - x[0][0][0][2]).abs() > 1e-7);
        
    }
}
