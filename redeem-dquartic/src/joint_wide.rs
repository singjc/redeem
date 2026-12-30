//! Training samples from a real DIA isolation window.
//!
//! Unlike [`crate::joint::joint_pair`], this keeps the acquired window as one source and
//! derives peptide-pure per-candidate shares from the one-source sample.

use std::collections::HashSet;

use rand::{rngs::StdRng, seq::SliceRandom, Rng, SeedableRng};

use crate::extract::Run;
use crate::joint::{kept_tracks, Candidate, JointParams, JointSample, NarrowMode};
use crate::window::{covers, grid, tracks, Params, Part, Query, MS1_MARGIN_TH};

/// Build a training sample from one acquired wide DIA window.
///
/// The window covering `anchor` is used exactly as acquired. Present candidates receive
/// independent sources made from the tracks retained by `kept_tracks`; overlapping candidate
/// tracks are split evenly. All other intensity remains unlabelled, or with
/// `mode.unassigned` goes to one extra source that no candidate owns.
pub fn joint_wide(
    run: &Run,
    queries: &[Query],
    anchor: &Query,
    p: &Params,
    jp: &JointParams,
    min_cos: f32,
    mode: NarrowMode,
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
        let Some(tracks) = kept_tracks(&tmp, c, 0, min_cos, mode.all_tracks) else {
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
    let t = tmp.rt.len();
    let n = tmp.ms2.mz.len();
    let owners: Vec<usize> = (0..n).map(|i| out_tracks.iter().filter(|tracks| tracks.contains(&i)).count()).collect();
    let unassigned = mode.unassigned && owners.contains(&0);
    let n_src = out_tracks.len() + unassigned as usize;
    let mut out_shares = vec![0.0f32; n * t * n_src];
    for i in 0..n {
        for cycle in 0..t {
            let row = &mut out_shares[(i * t + cycle) * n_src..(i * t + cycle + 1) * n_src];
            if owners[i] == 0 {
                if unassigned {
                    row[n_src - 1] = 1.0;
                }
                continue;
            }
            for (src, tracks) in out_tracks.iter().enumerate() {
                if tracks.contains(&i) {
                    row[src] = 1.0 / owners[i] as f32;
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
    fn wide_labels_real_peptides_and_background() {
        let p = Params { scans: 8, ppm: 10.0, min_points: 1 };
        let jp = JointParams { merge: 1, max_candidates: 8, negatives: 1 };
        let anchor = q("PEPTIDEK/2", 500.0, 107.5);
        let second = q("PEPTIDER/2", 550.0, 107.5);
        let negative = q("PEPTIDE/2", 600.0, 300.0);
        let (sa, ma, za) = crate::library::parse_precursor(&anchor.precursor_id).unwrap();
        let (sb, mb, zb) = crate::library::parse_precursor(&second.precursor_id).unwrap();
        let ions = |seq: &str, mods: &[Option<(u32, f64)>], z: i32| -> Vec<f64> {
            crate::library::fragment_mz(seq, mods).into_iter().flat_map(|f| {
                let mut v = vec![f[0], f[2]];
                if z >= 3 { v.extend([f[1], f[3]]); }
                v
            }).filter(|&m| (150.0..=2000.0).contains(&m)).collect()
        };
        let ia = ions(&sa, &ma, za);
        let ib = ions(&sb, &mb, zb);
        let common = ia.iter().copied().find(|&a| ib.iter().any(|&b| ((a - b).abs() / a) < 20e-6)).unwrap();
        let mut aa = vec![common];
        aa.extend(ia.iter().copied().filter(|&m| (m - common).abs() > 1e-5).take(3));
        let mut bb = vec![common];
        bb.extend(ib.iter().copied().filter(|&m| (m - common).abs() > 1e-5).take(3));
        assert_eq!(aa.len(), 4);
        assert_eq!(bb.len(), 4);
        let mut mzs = aa.clone();
        let extra: Vec<f64> = bb.iter().copied().filter(|m| !mzs.iter().any(|x| (x - m).abs() < 1e-5)).collect();
        mzs.extend(extra);
        mzs.push(1750.0);
        mzs.sort_by(f64::total_cmp);
        let scans = (0..16).map(|i| {
            let rt = 100.0 + i as f64;
            let gauss = |centre: f64| (-(rt - centre).powi(2) / 8.0).exp() as f32;
            let peaks = mzs.iter().map(|&mz| (mz, if mz == 1750.0 { 100.0 * gauss(100.0) } else { 100.0 * gauss(107.5) })).collect();
            Scan::new(rt, peaks)
        }).collect();
        let run = Run { ms1: Vec::new(), windows: vec![Window { lo: 400.0, hi: 1800.0, scans }] };
        let qs = vec![anchor, second, negative];
        let s = joint_wide(&run, &qs, &qs[0], &p, &jp, 0.8, NarrowMode::default(), 1).unwrap();
        assert_eq!(s.n_src, 2);
        assert_eq!(s.candidates[0].source, Some(0));
        assert_eq!(s.candidates[1].source, Some(1));
        assert!(s.candidates.iter().any(|c| c.source.is_none()));
        for (i, &mz) in s.ms2.mz.iter().enumerate() {
            let a = aa.iter().any(|&x| (x - mz as f64).abs() / x < 20e-6);
            let b = bb.iter().any(|&x| (x - mz as f64).abs() / x < 20e-6);
            let row = &s.shares[i * s.rt.len() * s.n_src..(i + 1) * s.rt.len() * s.n_src];
            if a && b { assert!(row.iter().all(|x| (*x - 0.5).abs() < 1e-6)); }
            else if a { assert!(row.chunks(2).all(|x| x[0] == 1.0 && x[1] == 0.0)); }
            else if b { assert!(row.chunks(2).all(|x| x[0] == 0.0 && x[1] == 1.0)); }
            else { assert!(row.iter().all(|&x| x == 0.0)); }
        }

        let mode = NarrowMode { all_tracks: false, unassigned: true };
        let u = joint_wide(&run, &qs, &qs[0], &p, &jp, 0.8, mode, 1).unwrap();
        assert_eq!(u.n_src, 3);
        assert!(u.candidates.iter().all(|c| c.source.map_or(true, |x| x < 2)));
        for (i, &mz) in u.ms2.mz.iter().enumerate() {
            let a = aa.iter().any(|&x| (x - mz as f64).abs() / x < 20e-6);
            let b = bb.iter().any(|&x| (x - mz as f64).abs() / x < 20e-6);
            let row = &u.shares[i * u.rt.len() * 3..(i + 1) * u.rt.len() * 3];
            for x in row.chunks(3) {
                assert!((x.iter().sum::<f32>() - 1.0).abs() < 1e-6);
                assert_eq!(x[2], if a || b { 0.0 } else { 1.0 });
            }
        }
    }
}
