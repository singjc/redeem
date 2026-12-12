//! Low-load augmentation.

use rand::Rng;
use rand_distr::{Distribution, Normal, Poisson};

/// Poisson thinning of log1p intensities: each intensity I becomes a draw with mean `keep * I`
/// (a normal approximation above a mean of 30). This mimics a lower sample load: fewer ions, more
/// shot noise, more empty bins. Zeros stay zero.
pub fn thin_log1p<R: Rng>(values: &mut [f32], keep: f64, rng: &mut R) {
    for x in values.iter_mut() {
        if *x <= 0.0 {
            continue;
        }
        let lambda = keep * f64::from(*x).exp_m1();
        let draw = if lambda < 30.0 {
            match Poisson::new(lambda.max(1e-12)) {
                Ok(p) => p.sample(rng),
                Err(_) => 0.0,
            }
        } else {
            Normal::new(lambda, lambda.sqrt())
                .map(|n| n.sample(rng).max(0.0))
                .unwrap_or(lambda)
        };
        *x = draw.ln_1p() as f32;
    }
}

/// Log-uniform keep fraction in `[min, 1]`.
pub fn keep_fraction<R: Rng>(min: f64, rng: &mut R) -> f64 {
    (min.ln() * rng.r#gen::<f64>()).exp()
}
