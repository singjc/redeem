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

/// Widest run of unsampled bins that [`fill_gaps`] bridges.
const MAX_GAP: usize = 3;

/// Fills RT bins that no spectrum reached. A window's RT bins are narrower than the cycle time on
/// many instruments, so traces alternate between sampled and empty bins. A bin is sampled when any
/// of its `cells` values (all fragments and IM bins) is above 0. Interior unsampled runs of at
/// most `MAX_GAP` bins get linear interpolation (in linear intensity) per cell from the sampled
/// bins on both sides. `values` is `[traces, bins, cells]` of log1p intensities.
pub fn fill_gaps(values: &mut [f32], traces: usize, bins: usize, cells: usize) {
    let at = |f: usize, t: usize, c: usize| (f * bins + t) * cells + c;
    let sampled: Vec<bool> = (0..bins)
        .map(|t| (0..traces).any(|f| (0..cells).any(|c| values[at(f, t, c)] > 0.0)))
        .collect();
    let mut last: Option<usize> = None;
    for t in 0..bins {
        if !sampled[t] {
            continue;
        }
        if let Some(a) = last.filter(|&a| t - a > 1 && t - a - 1 <= MAX_GAP) {
            for f in 0..traces {
                for c in 0..cells {
                    let (ya, yb) = (values[at(f, a, c)].exp_m1(), values[at(f, t, c)].exp_m1());
                    for g in a + 1..t {
                        let w = (g - a) as f32 / (t - a) as f32;
                        values[at(f, g, c)] = (ya + w * (yb - ya)).ln_1p();
                    }
                }
            }
        }
        last = Some(t);
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn fill_gaps_interpolates_interior_runs() {
        // One trace, 8 bins, one cell: sampled at 1, 3 and 7 (gap of 3 bins is bridged).
        let lin = [0.0f32, 2.0, 0.0, 4.0, 0.0, 0.0, 0.0, 8.0];
        let mut v: Vec<f32> = lin.iter().map(|x| x.ln_1p()).collect();
        super::fill_gaps(&mut v, 1, 8, 1);
        let got: Vec<f32> = v.iter().map(|x| x.exp_m1()).collect();
        let want = [0.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        for (g, w) in got.iter().zip(want) {
            assert!((g - w).abs() < 1e-4, "{got:?}");
        }
    }
}
