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
    let donor = Source { block: block.clone(), shift, scale: 1.0, mz_offset: 0.0 };
    let mut s = assemble_mixed(run, q, p, &block, &[donor])?;
    // Every window covers the precursor: own range = the block, as in `extract`.
    (s.own_lo, s.own_hi) = (s.lo, s.hi);
    Some(s)
}

/// Interference added by [`mix`]: the windows covering `mz`, taken `shift` seconds away and
/// scaled by `scale`.
#[derive(Debug, Clone, Copy)]
pub struct Donor {
    pub mz: f64,
    pub shift: f64,
    pub scale: f32,
}

/// Synthetic interference for any DIA run: the precursor's windows as acquired (target 1) plus
/// each donor's windows (target 0). Ion counts add, so the target is exact by construction.
/// Donor MS1 is moved by (source lo - donor lo) into the source isolation range, so its
/// precursors look co-isolated. `None` when the source or a donor has no window.
pub fn mix(run: &Run, q: &Query, p: &Params, donors: &[Donor]) -> Option<Sample> {
    let block: Vec<&Window> = run.windows.iter().filter(|w| covers(w, q.mz)).collect();
    let lo = block.iter().map(|w| w.lo).reduce(f64::min)?;
    let sources = donors
        .iter()
        .map(|d| {
            let b: Vec<&Window> = run.windows.iter().filter(|w| covers(w, d.mz)).collect();
            let d_lo = b.iter().map(|w| w.lo).reduce(f64::min)?;
            Some(Source { block: b, shift: d.shift, scale: d.scale, mz_offset: lo - d_lo })
        })
        .collect::<Option<Vec<_>>>()?;
    let mut s = assemble_mixed(run, q, p, &block, &sources)?;
    (s.own_lo, s.own_hi) = (s.lo, s.hi);
    Some(s)
}

/// Not-own signal summed into a sample.
struct Source<'a> {
    block: Vec<&'a Window>,
    shift: f64,
    scale: f32,
    /// Added to donor MS1 m/z (MS2 fragments keep their m/z).
    mz_offset: f64,
}

pub(crate) fn covers(w: &Window, mz: f64) -> bool {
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
    assemble_mixed(run, q, p, block, &[])
}

/// `block` as acquired (MS2 from windows covering the precursor is own), plus every donor
/// source (MS1 and MS2) as not-own signal.
fn assemble_mixed(run: &Run, q: &Query, p: &Params, block: &[&Window], donors: &[Source]) -> Option<Sample> {
    let t = p.scans.max(2);
    let reference = block.iter().find(|w| covers(w, q.mz) && w.scans.len() >= t)?;
    let (rt, edges) = grid(reference, q.rt, t);
    let lo = block.iter().map(|w| w.lo).fold(f64::INFINITY, f64::min);
    let hi = block.iter().map(|w| w.hi).fold(f64::NEG_INFINITY, f64::max);
    let (m_lo, m_hi) = (lo - MS1_MARGIN_TH, hi + MS1_MARGIN_TH);
    let mut ms1 = vec![Part::new(&run.ms1, 0)];
    ms1.extend(donors.iter().map(|d| Part { shift: d.shift, scale: d.scale, offset: d.mz_offset, ..Part::new(&run.ms1, 0) }));
    let (ms1, _) = tracks(&ms1, m_lo, m_hi, &edges, p, 1);
    // Source 1 = own (windows covering the precursor), 0 = everything else.
    let mut ms2: Vec<Part> = block.iter().map(|w| Part::new(&w.scans, covers(w, q.mz) as u16)).collect();
    for d in donors {
        ms2.extend(d.block.iter().map(|w| Part { shift: d.shift, scale: d.scale, ..Part::new(&w.scans, 0) }));
    }
    let (ms2, shares) = tracks(&ms2, 0.0, f64::INFINITY, &edges, p, 2);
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
        ms2_target: shares.chunks(2).map(|s| s[1]).collect(),
        library: Vec::new(),
        instrument: 0,
    })
}

/// The `t` cycles of `reference` centred on `rt`, and the `t + 1` bin edges between them.
pub(crate) fn grid(reference: &Window, rt: f64, t: usize) -> (Vec<f64>, Vec<f64>) {
    let rt: Vec<f64> = centred(&reference.scans, rt, t).iter().map(|s| s.rt).collect();
    let t = rt.len();
    let mut edges = Vec::with_capacity(t + 1);
    edges.push(rt[0] - (rt[1] - rt[0]) / 2.0);
    edges.extend(rt.windows(2).map(|w| (w[0] + w[1]) / 2.0));
    edges.push(rt[t - 1] + (rt[t - 1] - rt[t - 2]) / 2.0);
    (rt, edges)
}

/// Scans summed into a sample: taken `shift` s later, intensities times `scale`, m/z plus
/// `offset`, labelled with source `src`.
#[derive(Clone, Copy)]
pub(crate) struct Part<'a> {
    pub scans: &'a [Scan],
    pub shift: f64,
    pub scale: f32,
    pub offset: f64,
    pub src: u16,
}

impl<'a> Part<'a> {
    pub fn new(scans: &'a [Scan], src: u16) -> Self {
        Self { scans, shift: 0.0, scale: 1.0, offset: 0.0, src }
    }
}

/// Bins the peaks of every part within `[lo, hi]` (before its offset) onto the cycle grid and
/// groups them into tracks. Returns the tracks and, per `[track, cycle, source]`, the share of
/// the value from each of `n_src` sources (0 where the value is 0).
pub(crate) fn tracks(parts: &[Part], lo: f64, hi: f64, edges: &[f64], p: &Params, n_src: usize) -> (Tracks, Vec<f32>) {
    let mut pts = Vec::new();
    for part in parts {
        binned(&mut pts, part, lo - part.offset, hi - part.offset, edges);
    }
    group(&mut pts, edges.len() - 1, p, n_src)
}

/// Adds the peaks of `part.scans` within `[lo, hi]` as `(mz + offset, cycle, scale * I, src)`.
fn binned(pts: &mut Vec<(f64, usize, f32, u16)>, part: &Part, lo: f64, hi: f64, edges: &[f64]) {
    let (scans, shift) = (part.scans, part.shift);
    let a = scans.partition_point(|s| s.rt < edges[0] + shift);
    let b = scans.partition_point(|s| s.rt < edges[edges.len() - 1] + shift);
    for s in &scans[a..b] {
        let cycle = edges.partition_point(|&e| e <= s.rt - shift) - 1;
        let x = s.peaks.partition_point(|p| p.0 < lo);
        let y = s.peaks.partition_point(|p| p.0 <= hi);
        let peaks = s.peaks[x..y].iter().filter(|p| p.1 > 0.0);
        pts.extend(peaks.map(|&(mz, i)| (mz + part.offset, cycle, part.scale * i, part.src)));
    }
}

/// Groups points into m/z tracks no wider than `ppm`; returns the tracks and their per-source
/// shares `[track, cycle, n_src]`.
fn group(pts: &mut [(f64, usize, f32, u16)], t: usize, p: &Params, n_src: usize) -> (Tracks, Vec<f32>) {
    pts.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let (mut out, mut shares) = (Tracks::default(), Vec::new());
    let (mut row, mut by_src) = (vec![0f32; t], vec![0f32; t * n_src]);
    let mut i = 0;
    while i < pts.len() {
        let end = pts[i].0 * (1.0 + p.ppm * 1e-6);
        let j = i + pts[i..].partition_point(|x| x.0 <= end);
        row.fill(0.0);
        by_src.fill(0.0);
        let (mut mz_sum, mut int_sum) = (0.0, 0.0);
        for &(mz, c, int, src) in &pts[i..j] {
            row[c] += int;
            by_src[c * n_src + src as usize] += int;
            mz_sum += mz * int as f64;
            int_sum += int as f64;
        }
        if row.iter().filter(|&&x| x > 0.0).count() >= p.min_points {
            out.mz.push((mz_sum / int_sum) as f32);
            out.int.extend_from_slice(&row);
            shares.extend(by_src.iter().enumerate().map(|(k, &v)| match row[k / n_src] {
                r if r > 0.0 => v / r,
                _ => 0.0,
            }));
        }
        i = j;
    }
    (out, shares)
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

        // Mix: A's window plus B's window at the same RT, scaled by 0.5. Own intensity is still
        // exactly A's window, the rest is 0.5 x B's window, and B's MS1 (502.5) is moved by
        // -2 Th into A's range (500.5).
        let donor = Donor { mz: 502.5, shift: 0.0, scale: 0.5 };
        let mx = mix(&run, &q, &p, &[donor]).unwrap();
        let b_win = pair(&run, &Query { mz: 502.5, ..q.clone() }, &p, 1).unwrap();
        let own: f32 = mx.ms2.int.iter().zip(&mx.ms2_target).map(|(i, y)| i * y).sum();
        let other: f32 = mx.ms2.int.iter().zip(&mx.ms2_target).map(|(i, y)| i * (1.0 - y)).sum();
        let b_total: f32 = b_win.ms2.int.iter().sum();
        assert!((own - total).abs() / total < 1e-5, "{own} vs {total}");
        assert!((other - 0.5 * b_total).abs() / b_total < 1e-4, "{other} vs {}", 0.5 * b_total);
        assert_eq!(mx.ms2.mz, vec![300.1, 350.0, 400.2]);
        let ms1_500 = mx.ms1.mz.iter().position(|&m| (m - 500.5).abs() < 1e-3).unwrap();
        let at = |track: usize, c: usize| mx.ms1.int[track * 16 + c];
        assert!((at(ms1_500, 8) - 3.0 * (a[18] + 0.5 * b[18])).abs() / a[18] < 1e-4);
        assert!(mix(&run, &q, &p, &[Donor { mz: 900.0, ..donor }]).is_none());
    }
}
