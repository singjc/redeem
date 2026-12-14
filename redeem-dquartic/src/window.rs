//! Model inputs and narrow-to-wide training pairs, assembled on the fly from a [`Run`].
//!
//! Time axis: `scans` consecutive scans ("cycles") of the precursor's own isolation window,
//! centred on the query RT. Every other scan (MS1, other windows) is summed into the cycle whose
//! bin, halfway between neighbouring cycle times, contains its RT. MS1 and MS2 therefore share one
//! grid, even when MS1 is acquired several times per DIA cycle (Astral).
//!
//! - [`extract`]: the precursor as acquired (all windows covering it, summed).
//! - [`pair`]: `merge` adjacent narrow windows summed into one virtual wide window. The target is,
//!   for every MS2 (track, cycle), the share of the signal that came from the narrow window(s)
//!   isolating the precursor, i.e. what a narrow-window acquisition would have kept. Meant for
//!   narrow-window runs (e.g. Astral 2 Th); windows are adjacent in m/z order.

use serde::Deserialize;

use crate::extract::{Run, Scan, Window};

/// Extra m/z kept on each side of the isolation range for MS1 (covers M-1 isotopes at z = 1).
pub const MS1_MARGIN_TH: f64 = 1.1;

#[derive(Debug, Clone, Deserialize)]
pub struct Query {
    pub precursor_id: String,
    pub mz: f64,
    pub charge: i32,
    /// Seconds.
    pub rt: f64,
}

#[derive(Debug, Clone)]
pub struct Params {
    /// Cycles per window (T), at least 2.
    pub scans: usize,
    /// Tracks closer than this (ppm) are merged, e.g. the same fragment from two narrow windows.
    pub ppm: f64,
    /// Minimum non-zero cycles for a track to be kept.
    pub min_points: usize,
}

#[derive(Debug, Default)]
pub struct Tracks {
    pub mz: Vec<f32>,
    /// Row-major `[track, cycle]`.
    pub int: Vec<f32>,
}

/// The model input for one precursor, plus the MS2 target for training pairs.
pub struct Sample {
    pub query: Query,
    /// Isolation range of the (possibly virtual) MS2 window.
    pub lo: f32,
    pub hi: f32,
    /// Isolation range of the precursor's own window; MS2 values from it have target 1.
    /// At inference on wide windows this is a chosen virtual range around the precursor.
    pub own_lo: f32,
    pub own_hi: f32,
    /// `[T]` cycle times (seconds).
    pub rt: Vec<f32>,
    pub ms1: Tracks,
    pub ms2: Tracks,
    /// `[track, cycle]` share of each MS2 value from the precursor's own window(s), in [0, 1].
    pub ms2_target: Vec<f32>,
    /// Predicted fragments `(mz, relative intensity)` sorted by m/z; empty without a library.
    pub library: Vec<(f32, f32)>,
    /// Instrument-context id (foundation vocabulary; 0 = unknown).
    pub instrument: u32,
}

/// The precursor's window as acquired. `None` when no window covers it.
pub fn extract(run: &Run, q: &Query, p: &Params) -> Option<Sample> {
    let block: Vec<&Window> = run.windows.iter().filter(|w| covers(w, q.mz)).collect();
    assemble(run, q, p, &block)
}

/// Narrow-to-wide training pair: windows `[b, b + merge)` summed, where `b` is the
/// `merge`-aligned block holding the precursor's window.
pub fn pair(run: &Run, q: &Query, p: &Params, merge: usize) -> Option<Sample> {
    let first = run.windows.iter().position(|w| covers(w, q.mz))?;
    let b = first / merge * merge;
    let block: Vec<&Window> = run.windows[b..(b + merge).min(run.windows.len())].iter().collect();
    assemble(run, q, p, &block)
}

/// Overlay augmentation for any DIA run (no narrow windows needed): the precursor's windows as
/// acquired plus the same windows `shift` seconds away, summed (MS1 too). Values from the shifted
/// copy have target 0, so every peak's source is known by construction; with a library,
/// [`crate::library::peptide_target`] then narrows "own" to the peptide.
pub fn overlay(run: &Run, q: &Query, p: &Params, shift: f64) -> Option<Sample> {
    let block: Vec<&Window> = run.windows.iter().filter(|w| covers(w, q.mz)).collect();
    let mut s = assemble_shifted(run, q, p, &block, Some(shift))?;
    // Every window covers the precursor: own range = the block, as in `extract`.
    (s.own_lo, s.own_hi) = (s.lo, s.hi);
    Some(s)
}

fn covers(w: &Window, mz: f64) -> bool {
    w.lo <= mz && mz <= w.hi
}

/// The `n` scans closest to `rt`, shifted inwards at the run edges.
fn centred(scans: &[Scan], rt: f64, n: usize) -> &[Scan] {
    let n = n.min(scans.len());
    let start = scans
        .partition_point(|s| s.rt < rt)
        .saturating_sub(n / 2)
        .min(scans.len() - n);
    &scans[start..start + n]
}

fn assemble(run: &Run, q: &Query, p: &Params, block: &[&Window]) -> Option<Sample> {
    assemble_shifted(run, q, p, block, None)
}

/// `donor`: also add every scan `donor` seconds later (MS1 and MS2) as not-own signal.
fn assemble_shifted(run: &Run, q: &Query, p: &Params, block: &[&Window], donor: Option<f64>) -> Option<Sample> {
    let t = p.scans.max(2);
    let reference = block.iter().find(|w| covers(w, q.mz) && w.scans.len() >= t)?;
    let rt: Vec<f64> = centred(&reference.scans, q.rt, t).iter().map(|s| s.rt).collect();
    let mut edges = Vec::with_capacity(t + 1);
    edges.push(rt[0] - (rt[1] - rt[0]) / 2.0);
    edges.extend(rt.windows(2).map(|w| (w[0] + w[1]) / 2.0));
    edges.push(rt[t - 1] + (rt[t - 1] - rt[t - 2]) / 2.0);

    let lo = block.iter().map(|w| w.lo).fold(f64::INFINITY, f64::min);
    let hi = block.iter().map(|w| w.hi).fold(f64::NEG_INFINITY, f64::max);
    let mut pts = Vec::new();
    let shifts: Vec<(f64, bool)> = std::iter::once((0.0, true)).chain(donor.map(|d| (d, false))).collect();
    for &(shift, _) in &shifts {
        binned(&mut pts, &run.ms1, lo - MS1_MARGIN_TH, hi + MS1_MARGIN_TH, &edges, true, shift);
    }
    let (ms1, _) = group(&mut pts, t, p);
    pts.clear();
    for &(shift, original) in &shifts {
        for w in block {
            binned(&mut pts, &w.scans, 0.0, f64::INFINITY, &edges, original && covers(w, q.mz), shift);
        }
    }
    let (ms2, ms2_target) = group(&mut pts, t, p);
    let own = || block.iter().filter(|w| covers(w, q.mz));
    Some(Sample {
        query: q.clone(),
        lo: lo as f32,
        hi: hi as f32,
        own_lo: own().map(|w| w.lo).fold(f64::INFINITY, f64::min) as f32,
        own_hi: own().map(|w| w.hi).fold(f64::NEG_INFINITY, f64::max) as f32,
        rt: rt.iter().map(|&r| r as f32).collect(),
        ms1,
        ms2,
        ms2_target,
        library: Vec::new(),
        instrument: 0,
    })
}

/// Adds the peaks of `scans` within `[lo, hi]` as `(mz, cycle, intensity, own)`, taking each
/// scan from `shift` seconds later (0: as acquired).
fn binned(
    pts: &mut Vec<(f64, usize, f32, bool)>,
    scans: &[Scan],
    lo: f64,
    hi: f64,
    edges: &[f64],
    own: bool,
    shift: f64,
) {
    let a = scans.partition_point(|s| s.rt < edges[0] + shift);
    let b = scans.partition_point(|s| s.rt < edges[edges.len() - 1] + shift);
    for s in &scans[a..b] {
        let cycle = edges.partition_point(|&e| e <= s.rt - shift) - 1;
        let x = s.peaks.partition_point(|p| p.0 < lo);
        let y = s.peaks.partition_point(|p| p.0 <= hi);
        pts.extend(s.peaks[x..y].iter().filter(|p| p.1 > 0.0).map(|&(mz, i)| (mz, cycle, i, own)));
    }
}

/// Groups points into m/z tracks no wider than `ppm`; returns the tracks and their own-share.
fn group(pts: &mut [(f64, usize, f32, bool)], t: usize, p: &Params) -> (Tracks, Vec<f32>) {
    pts.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let (mut out, mut target) = (Tracks::default(), Vec::new());
    let (mut row, mut own) = (vec![0f32; t], vec![0f32; t]);
    let mut i = 0;
    while i < pts.len() {
        let end = pts[i].0 * (1.0 + p.ppm * 1e-6);
        let j = i + pts[i..].partition_point(|x| x.0 <= end);
        row.fill(0.0);
        own.fill(0.0);
        let (mut mz_sum, mut int_sum) = (0.0, 0.0);
        for &(mz, c, int, is_own) in &pts[i..j] {
            row[c] += int;
            if is_own {
                own[c] += int;
            }
            mz_sum += mz * int as f64;
            int_sum += int as f64;
        }
        if row.iter().filter(|&&x| x > 0.0).count() >= p.min_points {
            out.mz.push((mz_sum / int_sum) as f32);
            out.int.extend_from_slice(&row);
            target.extend(row.iter().zip(&own).map(|(&r, &o)| if r > 0.0 { o / r } else { 0.0 }));
        }
        i = j;
    }
    (out, target)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Gaussian elution over 40 cycles, apex at `apex`.
    fn elution(apex: f64, scale: f32) -> Vec<f32> {
        (0..40).map(|i| scale * (-((i as f64 - apex).powi(2)) / 8.0).exp() as f32).collect()
    }

    #[test]
    fn narrow_to_wide_pair() {
        // A (500.5, window 0) and B (502.5, window 1) co-elute 4 cycles apart. 300.1 is A's own
        // fragment, 400.2 is B's, 350.0 is shared. MS1 is acquired 3x per 3 s cycle.
        let (a, b) = (elution(18.0, 1e6), elution(22.0, 5e5));
        let cycle = |i: usize| i as f64 * 3.0;
        let ms1 = (0..120)
            .map(|k| Scan::new(k as f64, vec![(500.5, a[k / 3]), (502.5, b[k / 3])]))
            .collect();
        let win = |lo: f64, offset: f64, peaks: &dyn Fn(usize) -> Vec<(f64, f32)>| Window {
            lo,
            hi: lo + 2.0,
            scans: (0..40).map(|i| Scan::new(cycle(i) + offset, peaks(i))).collect(),
        };
        let run = Run {
            ms1,
            windows: vec![
                win(499.5, 1.1, &|i| vec![(300.1, a[i]), (350.0, a[i])]),
                win(501.5, 1.9, &|i| vec![(350.0, b[i]), (400.2, b[i])]),
            ],
        };
        let p = Params { scans: 16, ppm: 10.0, min_points: 3 };
        let q = Query { precursor_id: "A".into(), mz: 500.5, charge: 2, rt: cycle(18) };

        let s = pair(&run, &q, &p, 2).unwrap();
        assert_eq!((s.lo, s.hi), (499.5, 503.5));
        assert_eq!(s.rt.len(), 16);
        assert_eq!(s.rt[8], (cycle(18) + 1.1) as f32);
        assert_eq!(s.ms1.mz, vec![500.5, 502.5]);
        // Three MS1 scans land in each cycle.
        assert!((s.ms1.int[8] - 3.0 * a[18]).abs() / a[18] < 1e-5);
        assert_eq!(s.ms2.mz, vec![300.1, 350.0, 400.2]);
        let share = |track: usize, c: usize| s.ms2_target[track * 16 + c];
        assert_eq!((share(0, 8), share(2, 8)), (1.0, 0.0));
        let want = a[18] / (a[18] + b[18]);
        assert!((share(1, 8) - want).abs() < 1e-5, "{} vs {want}", share(1, 8));

        // merge = 1 is the narrow window itself: everything is the precursor's own.
        let narrow = pair(&run, &q, &p, 1).unwrap();
        assert_eq!(narrow.ms2.mz, vec![300.1, 350.0]);
        assert!(narrow.ms2_target.iter().all(|&x| x == 1.0 || x == 0.0));
        assert!(extract(&run, &Query { mz: 700.0, ..q.clone() }, &p).is_none());

        // Overlay: window 0 plus itself 30 s (10 cycles) later. Own intensity is exactly the
        // window as acquired; the shifted copy only adds not-own signal.
        let (ex, ov) = (extract(&run, &q, &p).unwrap(), overlay(&run, &q, &p, 30.0).unwrap());
        let own: f32 = ov.ms2.int.iter().zip(&ov.ms2_target).map(|(i, y)| i * y).sum();
        let total: f32 = ex.ms2.int.iter().sum();
        assert!((own - total).abs() / total < 1e-5, "{own} vs {total}");
        assert!(ov.ms2.int.iter().sum::<f32>() > 1.1 * total);
        assert!(ov.ms2_target.iter().any(|&y| y > 0.0 && y < 1.0));
    }
}
