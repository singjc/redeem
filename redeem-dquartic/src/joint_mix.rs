//! Interference-diffusion training augmentation.
//!
//! Donors are selected from a different elution time in the same store.  Their source labels are
//! intentionally not candidate labels: the joint collator treats the extra source as unassigned.

use rand::{rngs::StdRng, Rng, SeedableRng};

use crate::extract::Run;
use crate::joint::{joint_pair, JointParams, JointSample};
use crate::window::{covers, grid, tracks, Donor, Params, Part, Query, MS1_MARGIN_TH};

pub fn mixed_joint_pair(
    run: &Run,
    queries: &[Query],
    anchor: &Query,
    p: &Params,
    jp: &JointParams,
    donors: &[Donor],
    seed: u64,
) -> Option<JointSample> {
    let base = joint_pair(run, queries, anchor, p, jp, seed)?;
    if donors.is_empty() {
        return Some(base);
    }
    let t = p.scans.max(2);
    let first = run.windows.iter().position(|w| covers(w, anchor.mz))?;
    let b = first / jp.merge.max(1) * jp.merge.max(1);
    let block = &run.windows[b..(b + jp.merge.max(1)).min(run.windows.len())];
    let reference = block.iter().find(|w| covers(w, anchor.mz) && w.scans.len() >= t)?;
    let (rt, _) = grid(reference, anchor.rt, t);
    let mut edges = Vec::with_capacity(t + 1);
    edges.push(rt[0] - (rt[1] - rt[0]) / 2.0);
    for pair in rt.windows(2) { edges.push((pair[0] + pair[1]) / 2.0); }
    edges.push(rt[t - 1] + (rt[t - 1] - rt[t - 2]) / 2.0);
    let source_lo = block.iter().map(|w| w.lo).fold(f64::INFINITY, f64::min);
    let source_hi = block.iter().map(|w| w.hi).fold(f64::NEG_INFINITY, f64::max);
    let mut ms1_parts = vec![Part::new(&run.ms1, 0)];
    let mut ms2_parts: Vec<Part> = block.iter().enumerate().map(|(i, w)| Part::new(&w.scans, i as u16)).collect();
    let mut n_src = block.len();
    for d in donors {
        let donor_block: Vec<&crate::extract::Window> = run.windows.iter().filter(|w| covers(w, d.mz)).collect();
        let donor_lo = donor_block.iter().map(|w| w.lo).reduce(f64::min)?;
        let src = n_src as u16;
        // MS1 tracks are built with a single source (their shares are discarded), so donor MS1
        // parts must use source 0; a donor index here overran the share buffer (59548576).
        ms1_parts.push(Part { shift: d.shift, scale: d.scale, offset: source_lo - donor_lo, ..Part::new(&run.ms1, 0) });
        ms2_parts.extend(donor_block.iter().map(|w| Part { shift: d.shift, scale: d.scale, ..Part::new(&w.scans, src) }));
        n_src += 1;
    }
    let (ms1, _) = tracks(&ms1_parts, source_lo - MS1_MARGIN_TH, source_hi + MS1_MARGIN_TH, &edges, p, 1);
    let (ms2, shares) = tracks(&ms2_parts, 0.0, f64::INFINITY, &edges, p, n_src);
    if ms2.mz.is_empty() { return None; }
    Some(JointSample { lo: base.lo, hi: base.hi, rt: base.rt, ms1, ms2, n_src, shares, candidates: base.candidates })
}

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
    use crate::extract::Scan;

    /// DESIGN experiment 3: donor labels are exact and remain unassigned to candidates.
    #[test]
    fn design_test_3_donors_are_interference_only() {
        let p = Params { scans: 1, ppm: 10.0, min_points: 1 };
        let own = vec![Scan::new(0.0, vec![(300.0, 10.0)])];
        let donor = vec![Scan::new(0.0, vec![(300.0, 5.0)])];
        let edges = [-1.0, 1.0];
        let (clean, clean_y) = tracks(&[Part::new(&own, 0)], 0.0, f64::INFINITY, &edges, &p, 2);
        let (mixed, y) = tracks(&[
            Part::new(&own, 0),
            Part { scale: 0.5, ..Part::new(&donor, 1) },
        ], 0.0, f64::INFINITY, &edges, &p, 2);
        assert_eq!(mixed.int.len(), 1);
        assert!((y[0] + y[1] - 1.0).abs() < 1e-6);
        assert!((y[1] - 0.2).abs() < 1e-6);
        assert!((clean.int[0] * clean_y[0] - mixed.int[0] * y[0]).abs() < 1e-5);
        assert!((mixed.int[0] * y[1] - 2.5).abs() < 1e-5);
    }
}
