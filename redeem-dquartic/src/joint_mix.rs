//! Interference-diffusion training augmentation.
//!
//! Donors are selected from a different elution time in the same store.  Their source labels are
//! intentionally not candidate labels: the joint collator treats the extra source as unassigned.

use rand::{rngs::StdRng, Rng, SeedableRng};

use crate::window::{Donor, Query};

/// Select between one and `max_donors` donor windows, with exact source identity retained in the
/// returned `Donor` values.  The caller uses `window::tracks` to assemble the sources, so no peak
/// binning logic is duplicated here.
pub fn donors_for(queries: &[Query], anchor: &Query, max_donors: usize, scale: (f32, f32), seed: u64) -> Vec<Donor> {
    if max_donors == 0 || queries.is_empty() {
        return Vec::new();
    }
    let mut rng = StdRng::seed_from_u64(seed);
    let mut candidates: Vec<&Query> = queries.iter().filter(|q| (q.rt - anchor.rt).abs() > 120.0).collect();
    if candidates.is_empty() {
        return Vec::new();
    }
    let n = rng.gen_range(1..=max_donors.min(candidates.len()));
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let i = rng.gen_range(0..candidates.len());
        let q = candidates.swap_remove(i);
        let lo = scale.0.min(scale.1).max(0.0);
        let hi = scale.0.max(scale.1).max(lo);
        out.push(Donor { mz: q.mz, shift: anchor.rt - q.rt, scale: rng.gen_range(lo..=hi) });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// DESIGN experiment 3: donor selection is RT-separated and has no target-source label.
    #[test]
    fn design_test_3_donors_are_interference_only() {
        let q = |id: &str, mz: f64, rt: f64| Query { precursor_id: id.into(), mz, charge: 2, rt };
        let anchor = q("a", 500.0, 100.0);
        let qs = vec![anchor.clone(), q("near", 510.0, 150.0), q("far", 520.0, 300.1), q("far2", 530.0, -100.1)];
        let ds = donors_for(&qs, &anchor, 2, (0.1, 1.0), 7);
        assert!((1..=2).contains(&ds.len()));
        assert!(ds.iter().all(|d| (d.scale >= 0.1) && (d.scale <= 1.0)));
        assert!(ds.iter().all(|d| (d.shift.abs() > 120.0)));
    }
}
