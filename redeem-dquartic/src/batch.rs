//! Pads [`Sample`]s into candle tensors for training and inference.

use candle_core::{Device, Result, Tensor};
use serde::Serialize;

use crate::library;
use crate::window::{Sample, Tracks};

/// One padded batch. `N` / `M` are the largest MS2 / MS1 track counts in the batch, capped.
pub struct Batch {
    /// `[B, N, T]` ln(1 + I).
    pub ms2: Tensor,
    /// `[B, N]` track m/z.
    pub ms2_mz: Tensor,
    /// `[B, N]` 1 for real tracks, 0 for padding.
    pub ms2_mask: Tensor,
    /// `[B, N, T]` share of each MS2 value from the precursor's own window(s).
    pub target: Tensor,
    /// `[B, M, T]` ln(1 + I).
    pub ms1: Tensor,
    pub ms1_mz: Tensor,
    pub ms1_mask: Tensor,
    /// `[B, M]` 1 if the MS1 track lies in the precursor's own isolation window.
    pub ms1_own: Tensor,
    /// `[B, N]` predicted relative intensity of the library fragment each MS2 track matches
    /// (20 ppm), 0 if none or without a library.
    pub ms2_lib: Tensor,
    /// `[B, 2]` precursor m/z and charge.
    pub precursor: Tensor,
    /// `[B, 2]` widths (Th) of the MS2 window and of the own isolation window.
    pub width: Tensor,
    /// `[B]` instrument-context ids (u32).
    pub instrument: Tensor,
    /// Per-sample identity, time grid and isolation ranges (for reports and outputs).
    pub meta: Vec<Meta>,
}

#[derive(Debug, Clone, Serialize)]
pub struct Meta {
    pub precursor_id: String,
    pub mz: f64,
    pub charge: i32,
    pub rt: Vec<f32>,
    pub lo: f32,
    pub hi: f32,
    pub own_lo: f32,
    pub own_hi: f32,
}

impl Batch {
    pub fn to_device(&self, d: &Device) -> Result<Self> {
        Ok(Self {
            ms2: self.ms2.to_device(d)?,
            ms2_mz: self.ms2_mz.to_device(d)?,
            ms2_mask: self.ms2_mask.to_device(d)?,
            target: self.target.to_device(d)?,
            ms1: self.ms1.to_device(d)?,
            ms1_mz: self.ms1_mz.to_device(d)?,
            ms1_mask: self.ms1_mask.to_device(d)?,
            ms1_own: self.ms1_own.to_device(d)?,
            ms2_lib: self.ms2_lib.to_device(d)?,
            precursor: self.precursor.to_device(d)?,
            width: self.width.to_device(d)?,
            instrument: self.instrument.to_device(d)?,
            meta: self.meta.clone(),
        })
    }
}

pub const ISOTOPE_DA: f64 = 1.003_355;

/// True if `mz` is isotope 0..=3 of the query precursor (within [`ISOTOPE_PPM`]).
pub fn is_precursor_isotope(s: &Sample, mz: f32) -> bool {
    let iso = (mz as f64 - s.query.mz) * s.query.charge as f64 / ISOTOPE_DA;
    let off_da = (iso.round() - iso).abs() * ISOTOPE_DA / s.query.charge as f64;
    off_da < ISOTOPE_PPM * 1e-6 * mz as f64 && (-0.5..=3.5).contains(&iso)
}

/// m/z tolerance (ppm) for a precursor isotope in MS1.
pub const ISOTOPE_PPM: f64 = 15.0;

/// Collates samples that share the same cycle count T. Keeps the `max_ms2` / `max_ms1` most
/// intense tracks per sample; MS1 tracks in the own window or on the precursor's isotopes are
/// always kept.
pub fn collate(samples: &[Sample], max_ms2: usize, max_ms1: usize, device: &Device) -> Result<Batch> {
    let t = samples[0].rt.len();
    let [ms2, ms2_mz, ms2_mask, target] =
        pad(samples, |s| (&s.ms2, Some(&s.ms2_target[..])), |_, _| false, max_ms2, t, device)?;
    let own = |s: &Sample, mz: f32| s.own_lo <= mz && mz <= s.own_hi;
    let pin = |s: &Sample, mz: f32| own(s, mz) || is_precursor_isotope(s, mz);
    let [ms1, ms1_mz, ms1_mask, _] = pad(samples, |s| (&s.ms1, None), pin, max_ms1, t, device)?;
    let flags: Vec<f32> = samples
        .iter()
        .zip(ms1_mz.to_vec2::<f32>()?)
        .flat_map(|(s, mz)| mz.into_iter().map(move |m| own(s, m) as u8 as f32))
        .collect();
    let ms1_own = Tensor::from_vec(flags, ms1_mask.dims(), device)?.mul(&ms1_mask)?;
    let lib: Vec<f32> = samples
        .iter()
        .zip(ms2_mz.to_vec2::<f32>()?)
        .flat_map(|(s, mz)| mz.into_iter().map(move |m| if m > 0.0 { library::matched(&s.library, m, 20.0) } else { 0.0 }))
        .collect();
    let ms2_lib = Tensor::from_vec(lib, ms2_mask.dims(), device)?;
    let precursor: Vec<f32> =
        samples.iter().flat_map(|s| [s.query.mz as f32, s.query.charge as f32]).collect();
    let precursor = Tensor::from_vec(precursor, (samples.len(), 2), device)?;
    let width: Vec<f32> = samples.iter().flat_map(|s| [s.hi - s.lo, s.own_hi - s.own_lo]).collect();
    let width = Tensor::from_vec(width, (samples.len(), 2), device)?;
    let instrument = Tensor::from_vec(samples.iter().map(|s| s.instrument).collect::<Vec<u32>>(), samples.len(), device)?;
    let meta = samples
        .iter()
        .map(|s| Meta {
            precursor_id: s.query.precursor_id.clone(),
            mz: s.query.mz,
            charge: s.query.charge,
            rt: s.rt.clone(),
            lo: s.lo,
            hi: s.hi,
            own_lo: s.own_lo,
            own_hi: s.own_hi,
        })
        .collect();
    Ok(Batch { ms2, ms2_mz, ms2_mask, target, ms1, ms1_mz, ms1_mask, ms1_own, ms2_lib, precursor, width, instrument, meta })
}

/// Keeps each sample's `cap` most intense tracks (`pin`ned first, in m/z order) and zero-pads
/// to the batch max. Returns `[int, mz, mask, target]`.
// ponytail: hard top-N cut by total intensity; revisit if dropped weak tracks matter.
fn pad<'a>(
    samples: &'a [Sample],
    tracks: impl Fn(&'a Sample) -> (&'a Tracks, Option<&'a [f32]>),
    pin: impl Fn(&Sample, f32) -> bool,
    cap: usize,
    t: usize,
    device: &Device,
) -> Result<[Tensor; 4]> {
    let keep: Vec<Vec<usize>> = samples
        .iter()
        .map(|s| {
            let tr = tracks(s).0;
            let mut idx: Vec<usize> = (0..tr.mz.len()).collect();
            if idx.len() > cap {
                let key = |i: usize| (pin(s, tr.mz[i]), tr.int[i * t..(i + 1) * t].iter().sum::<f32>());
                idx.select_nth_unstable_by(cap, |&a, &b| {
                    let (ka, kb) = (key(a), key(b));
                    kb.0.cmp(&ka.0).then(kb.1.total_cmp(&ka.1))
                });
                idx.truncate(cap);
                idx.sort_unstable();
            }
            idx
        })
        .collect();
    let (b, n) = (samples.len(), keep.iter().map(Vec::len).max().unwrap_or(0).max(1));
    let (mut int, mut tgt) = (vec![0f32; b * n * t], vec![0f32; b * n * t]);
    let (mut mz, mut mask) = (vec![0f32; b * n], vec![0f32; b * n]);
    for (bi, (s, idx)) in samples.iter().zip(&keep).enumerate() {
        let (tr, target) = tracks(s);
        for (k, &i) in idx.iter().enumerate() {
            let (dst, src) = ((bi * n + k) * t, i * t);
            for c in 0..t {
                int[dst + c] = tr.int[src + c].ln_1p();
            }
            if let Some(target) = target {
                tgt[dst..dst + t].copy_from_slice(&target[src..src + t]);
            }
            mz[bi * n + k] = tr.mz[i];
            mask[bi * n + k] = 1.0;
        }
    }
    Ok([
        Tensor::from_vec(int, (b, n, t), device)?,
        Tensor::from_vec(mz, (b, n), device)?,
        Tensor::from_vec(mask, (b, n), device)?,
        Tensor::from_vec(tgt, (b, n, t), device)?,
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::window::Query;

    fn sample(n: usize, t: usize) -> Sample {
        // Track i has intensity i + 1 in every cycle and target share 0.5.
        let tracks = Tracks {
            mz: (0..n).map(|i| 100.0 + i as f32).collect(),
            int: (0..n).flat_map(|i| vec![i as f32 + 1.0; t]).collect(),
        };
        Sample {
            query: Query { precursor_id: "x".into(), mz: 500.0, charge: 2, rt: 0.0 },
            lo: 499.0,
            hi: 501.0,
            own_lo: 499.0,
            own_hi: 501.0,
            rt: vec![0.0; t],
            ms2_target: vec![0.5; n * t],
            library: vec![(102.0, 0.7)],
            instrument: 0,
            ms1: Tracks { mz: vec![500.0], int: vec![1.0; t] },
            ms2: tracks,
        }
    }

    #[test]
    fn pads_and_caps() {
        let b = collate(&[sample(5, 4), sample(2, 4)], 3, 3, &Device::Cpu).unwrap();
        assert_eq!(b.ms2.dims(), &[2, 3, 4]);
        assert_eq!(b.ms1.dims(), &[2, 1, 4]);
        // Sample 0 keeps its 3 most intense tracks (m/z 102..104), in m/z order.
        let mz: Vec<Vec<f32>> = b.ms2_mz.to_vec2().unwrap();
        assert_eq!(mz, vec![vec![102.0, 103.0, 104.0], vec![100.0, 101.0, 0.0]]);
        let mask: Vec<Vec<f32>> = b.ms2_mask.to_vec2().unwrap();
        assert_eq!(mask[1], vec![1.0, 1.0, 0.0]);
        let tgt: Vec<Vec<Vec<f32>>> = b.target.to_vec3().unwrap();
        assert_eq!((tgt[0][0][0], tgt[1][2][0]), (0.5, 0.0));
        let lib: Vec<Vec<f32>> = b.ms2_lib.to_vec2().unwrap();
        assert_eq!(lib[0], vec![0.7, 0.0, 0.0]);
        let int: Vec<Vec<Vec<f32>>> = b.ms2.to_vec3().unwrap();
        assert!((int[0][2][0] - 5f32.ln_1p()).abs() < 1e-6);
    }
}
