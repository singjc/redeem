use crate::io::pin::RowMeta;
use crate::learn::folds::{fast_uint_hash, place, FoldMap};
use crate::learn::seed::{Purpose, SeedScheme, Seeds};
use rayon::prelude::*;

fn scan_hash(m: &RowMeta) -> u32 {
    fast_uint_hash(m.file) ^ fast_uint_hash(m.scan as u32).wrapping_shl(1)
}

pub fn folds_by_spectrum(meta: &[RowMeta], k: usize, seed: u64) -> Vec<u8> {
    let k = k.max(1);
    let n = meta.len();
    if n == 0 {
        return vec![0u8; n];
    }
    let mut order: Vec<(u32, u32, u32, i8, u32)> = (0..n)
        .into_par_iter()
        .map(|i| {
            let m = &meta[i];
            (scan_hash(m), m.file, m.scan as u32, -m.label, i as u32)
        })
        .collect();
    order.par_sort_unstable();
    place(&order, |o| o.2, |o| o.4, k, fold_seed(seed))
}

fn fold_seed(seed: u64) -> u64 {
    Seeds {
        root: seed,
        scheme: SeedScheme::Percolator,
    }
    .of(Purpose::Folds)
}

/// The cross-validation unit of each row: the peptide sequence (`RowMeta::sequence`) of the
/// first row of its spectrum (file and scan), which is the spectrum's rank-1 match because the
/// PIN lists a spectrum's rows best first. Every row of a spectrum gets the same unit, and
/// spectra whose best match is the same peptide (neighbouring scans of one precursor, other
/// charges, other peptidoforms) share a unit. A spectrum's key never depends on its lower
/// ranks, so units do not chain into one large group.
pub fn fold_groups(meta: &[RowMeta]) -> Vec<u32> {
    let n = meta.len();
    let mut by_spectrum: Vec<(u32, u64, u32)> = (0..n)
        .into_par_iter()
        .map(|i| (meta[i].file, meta[i].scan, i as u32))
        .collect();
    by_spectrum.par_sort_unstable();
    let mut unit = vec![0u32; n];
    let mut key = 0u32;
    for (pos, &(file, scan, i)) in by_spectrum.iter().enumerate() {
        if pos == 0 || (by_spectrum[pos - 1].0, by_spectrum[pos - 1].1) != (file, scan) {
            key = meta[i as usize].sequence;
        }
        unit[i as usize] = key;
    }
    unit
}

pub(crate) fn largest_unit(unit: &[u32]) -> usize {
    let mut sorted = unit.to_vec();
    sorted.par_sort_unstable();
    sorted
        .chunk_by(|a, b| a == b)
        .map(<[u32]>::len)
        .max()
        .unwrap_or(0)
}

/// Cross-validation folds in which no precursor is split: every unit of `fold_groups` goes
/// to one fold, so no spectrum is scored by a model trained on another spectrum whose best
/// match is the same peptide sequence. Units are placed as `folds_by_spectrum` places
/// spectra: a random fold per unit, sizes balanced, no fold left empty while units remain.
/// When one unit holds more than half a fold's share of the rows (a PIN whose peptide cells
/// collapse to few sequences), folds cannot be balanced by unit and the folds are made by
/// spectrum instead.
pub fn folds_by_precursor(meta: &[RowMeta], k: usize, seed: u64) -> Vec<u8> {
    let k = k.max(1);
    let n = meta.len();
    if n == 0 {
        return vec![0u8; n];
    }
    let unit = fold_groups(meta);
    if largest_unit(&unit) * 2 * k > n {
        return folds_by_spectrum(meta, k, seed);
    }
    FoldMap::balanced_table(unit, |i| meta[i].label, k, fold_seed(seed))
}
