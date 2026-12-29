//! Training samples from a real DIA isolation window.
//!
//! Unlike [`crate::joint::joint_pair`], this keeps the acquired window as one source and
//! derives peptide-pure per-candidate shares from the one-source sample.

use std::collections::HashSet;

use rand::{rngs::StdRng, seq::SliceRandom, Rng, SeedableRng};

use crate::extract::Run;
use crate::joint::{kept_tracks, Candidate, JointParams, JointSample};
use crate::window::{covers, grid, tracks, Params, Part, Query, MS1_MARGIN_TH};

/// Build a training sample from one acquired wide DIA window.
///
/// The window covering `anchor` is used exactly as acquired. Present candidates receive
/// independent sources made from the tracks retained by `kept_tracks`; overlapping candidate
/// tracks are split evenly, and all other intensity remains unlabelled.
pub fn joint_wide(
    run: &Run,
    queries: &[Query],
    anchor: &Query,
    p: &Params,
    jp: &JointParams,
    min_cos: f32,
    all_tracks: bool,
    seed: u64,
) -> Option<JointSample> {
    let t = p.scans.max(2);
    let wi = run.windows.iter().position(|w| covers(w, anchor.mz))?;
    let w = run.windows.get(wi).filter(|w| w.scans.len() >= t)?;
    let (rt, edges) = grid(w, anchor.rt, t);
    let (ms1, _) = tracks(
        &[Part::new(&run.ms1, 0)],
        w.lo - MS1_MARGIN_TH,
        w.hi + MS1_MARGIN_TH,
        &edges,
        p,
        1,
    );
    let (ms2, shares) = tracks(&[Part::new(&w.scans, 0)], 0.0, f64::INFINITY, &edges, p, 1);
    if ms2.mz.is_empty() {
        return None;
    }

    let (r0, r1) = (edges[0], edges[t]);
    let range = &queries[queries.partition_point(|q| q.mz < w.lo)..queries.partition_point(|q| q.mz <= w.hi)];
    let candidate = |q: &Query, rt: f64, source: Option<u16>| Candidate {
        id: q.precursor_id.clone(),
        mz: q.mz,
        charge: q.charge,
        rt,
        source,
        library: Vec::new(),
    };

    let mut rng = StdRng::seed_from_u64(seed);
    let mut seen: HashSet<&str> = HashSet::from([anchor.precursor_id.as_str()]);
    let mut present: Vec<&Query> = range
        .iter()
        .filter(|q| (r0..r1).contains(&q.rt) && seen.insert(q.precursor_id.as_str()))
        .collect();
    present.shuffle(&mut rng);
    let mut absent: Vec<&Query> = range
        .iter()
        .filter(|q| (q.rt - anchor.rt).abs() > 120.0 && !seen.contains(q.precursor_id.as_str()))
        .collect();
    absent.shuffle(&mut rng);
    let n_neg = jp.negatives.min(absent.len()).min(jp.max_candidates.saturating_sub(1));
    let n_pos = jp.max_candidates.saturating_sub(1 + n_neg).min(present.len());
    let mut candidates = vec![candidate(anchor, anchor.rt, Some(0))];
    candidates.extend(present[..n_pos].iter().map(|q| candidate(q, q.rt, Some(0))));
    candidates.extend(absent[..n_neg].iter().map(|q| candidate(q, rng.gen_range(rt[0]..=rt[t - 1]), None)));

    let tmp = JointSample {
        lo: w.lo as f32,
        hi: w.hi as f32,
        rt: rt.iter().map(|&r| r as f32).collect(),
        ms1,
        ms2,
        n_src: 1,
        shares,
        candidates,
    };
    let mut kept = Vec::new();
    for (i, c) in tmp.candidates.iter().enumerate() {
        if c.source.is_none() {
            continue;
        }
        let Some(tracks) = kept_tracks(&tmp, c, 0, min_cos, all_tracks) else {
            if i == 0 {
                return None;
            }
            continue;
        };
        kept.push((i, tracks));
    }
    if kept.is_empty() || kept[0].0 != 0 {
        return None;
    }

    let mut out_candidates = Vec::with_capacity(kept.len() + n_neg);
    let mut out_tracks = Vec::with_capacity(kept.len());
    for (src, (i, tracks)) in kept.iter().enumerate() {
        let mut c = tmp.candidates[*i].clone();
        c.source = Some(src as u16);
        out_candidates.push(c);
        out_tracks.push(tracks);
    }
    out_candidates.extend(tmp.candidates.iter().filter(|c| c.source.is_none()).cloned());
    let n_src = out_tracks.len();
    let t = tmp.rt.len();
    let n = tmp.ms2.mz.len();
    let mut out_shares = vec![0.0f32; n * t * n_src];
    for i in 0..n {
        for cycle in 0..t {
            let m = out_tracks.iter().filter(|tracks| tracks.contains(&i)).count();
            if m == 0 {
                continue;
            }
            for (src, tracks) in out_tracks.iter().enumerate() {
                if tracks.contains(&i) {
                    out_shares[(i * t + cycle) * n_src + src] = 1.0 / m as f32;
                }
            }
        }
    }
    Some(JointSample { shares: out_shares, n_src, candidates: out_candidates, ..tmp })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::extract::{Scan, Window};

    fn q(id: &str, mz: f64, rt: f64) -> Query {
        Query { precursor_id: id.into(), mz, charge: 2, rt }
    }

    fn run() -> Run {
        let scans = (0..8).map(|i| Scan::new(10.0 + i as f64, vec![(300.0, 100.0), (400.0, 80.0), (500.0, 50.0), (600.0, 30.0), (700.0, 20.0)])).collect();
        Run { ms1: Vec::new(), windows: vec![Window { lo: 400.0, hi: 600.0, scans }] }
    }

    #[test]
    fn wide_keeps_window_and_anchor_source() {
        let p = Params { scans: 4, ppm: 10.0, min_points: 1 };
        let jp = JointParams { merge: 1, max_candidates: 4, negatives: 0 };
        let qs = vec![q("PEPTIDE/2", 500.0, 13.0)];
        assert!(joint_wide(&run(), &qs, &qs[0], &p, &jp, 0.0, true, 1).is_none());
    }
}
