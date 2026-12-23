//! Cross-validation folds balanced over units: every row of a unit goes to one fold, units are
//! placed in a seeded ParkMiller order as Percolator places spectra, fold sizes stay balanced and
//! no fold is left empty while units remain. A hashed map gives the fold of a unit from a seeded
//! hash instead, so streamed rows can be scored without a table.

use crate::learn::hash::{fnv1a64_extend, splitmix64, FNV1A64_OFFSET, SPLITMIX_GOLDEN};
use rayon::prelude::*;

const PARK_MILLER_MODULUS: u64 = 4_294_967_291;

struct ParkMiller(u64);

impl ParkMiller {
    fn new(seed: u64) -> ParkMiller {
        match seed % PARK_MILLER_MODULUS {
            0 => ParkMiller(1),
            s => ParkMiller(s),
        }
    }

    fn next(&mut self) -> u64 {
        self.0 = (self.0 * 279_470_273) % PARK_MILLER_MODULUS;
        self.0
    }
}

pub fn fast_uint_hash(x: u32) -> u32 {
    let x = ((x >> 16) ^ x).wrapping_mul(0x045d_9f3b);
    let x = ((x >> 16) ^ x).wrapping_mul(0x045d_9f3b);
    (x >> 16) ^ x
}

/// A fold for every row of a table.
pub enum FoldMap {
    /// The fold of each row, out of `k` folds.
    Table { k: usize, fold: Vec<u8> },
    /// The fold of each row is a function of its unit.
    Hashed(HashedFolds),
}

/// The hash that maps a unit and a seed to a fold.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HashMix {
    /// SplitMix64 of the seed xor the unit times the golden ratio constant.
    Splitmix,
    /// The unit xor the seed, times the golden ratio constant.
    GoldenMul,
}

/// The most folds a map holds: a table keeps each row's fold in a `u8`.
pub const MAX_FOLDS: usize = u8::MAX as usize + 1;

/// `k` limited to `1..=MAX_FOLDS`, the fold counts every map in this module accepts.
fn fold_count(k: usize) -> usize {
    k.clamp(1, MAX_FOLDS)
}

/// Folds as a function of the unit: `k` folds (taken as at least 1), the seed and the hash
/// that mixes them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HashedFolds {
    pub k: usize,
    pub seed: u64,
    pub mix: HashMix,
}

/// Identity of a fold map: equal ids mean the same fold for every row. Results kept by fold
/// (held-out scores, q-value step functions) record the id of the map they were made with, so
/// two of them made with different maps are never combined.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FoldMapId(pub u64);

impl HashedFolds {
    /// The fold of `unit`.
    #[inline]
    pub fn fold_of(&self, unit: u64) -> usize {
        let k = self.k.max(1) as u64;
        match self.mix {
            HashMix::Splitmix => {
                let z = splitmix64(self.seed ^ unit.wrapping_mul(SPLITMIX_GOLDEN));
                (z % k) as usize
            }
            HashMix::GoldenMul => ((unit ^ self.seed).wrapping_mul(SPLITMIX_GOLDEN) % k) as usize,
        }
    }

    /// The id of this map.
    pub fn id(&self) -> FoldMapId {
        let mix = match self.mix {
            HashMix::Splitmix => 0u8,
            HashMix::GoldenMul => 1u8,
        };
        let h = fnv1a64_extend(FNV1A64_OFFSET, [1u8, mix]);
        let h = fnv1a64_extend(h, (self.k.max(1) as u64).to_le_bytes());
        FoldMapId(fnv1a64_extend(h, self.seed.to_le_bytes()))
    }
}

impl FoldMap {
    /// Folds in which every unit goes to one fold, as a table: see [`FoldMap::balanced_table`].
    pub fn balanced(
        unit: Vec<u32>,
        label: impl Fn(usize) -> i8 + Sync,
        k: usize,
        seed: u64,
    ) -> FoldMap {
        FoldMap::Table {
            k: fold_count(k),
            fold: FoldMap::balanced_table(unit, label, k, seed),
        }
    }

    /// The fold of each row, every unit in one fold: rows are ordered by the hash of their
    /// unit, the unit, the negated label (`label(i)` of row `i`) and the row, then placed by
    /// [`place`].
    pub fn balanced_table(
        unit: Vec<u32>,
        label: impl Fn(usize) -> i8 + Sync,
        k: usize,
        seed: u64,
    ) -> Vec<u8> {
        let n = unit.len();
        let mut order: Vec<(u32, u32, i8, u32)> = (0..n)
            .into_par_iter()
            .map(|i| (fast_uint_hash(unit[i]), unit[i], -label(i), i as u32))
            .collect();
        drop(unit);
        order.par_sort_unstable();
        place(&order, |o| o.1, |o| o.3, k, seed)
    }

    /// The fold of row `i`, whose unit is `unit`.
    #[inline]
    pub fn fold_of_row(&self, i: usize, unit: u64) -> usize {
        match self {
            FoldMap::Table { fold, .. } => usize::from(fold[i]),
            FoldMap::Hashed(h) => h.fold_of(unit),
        }
    }

    /// The id of this map: of its folds for a table, of its parameters for a hashed map.
    pub fn id(&self) -> FoldMapId {
        match self {
            FoldMap::Table { k, fold } => {
                let h = fnv1a64_extend(FNV1A64_OFFSET, [0u8]);
                let h = fnv1a64_extend(h, (*k as u64).to_le_bytes());
                FoldMapId(fnv1a64_extend(h, fold.iter()))
            }
            FoldMap::Hashed(h) => h.id(),
        }
    }
}

/// The fold of each row of `order`, rows sorted so that the rows of a unit are consecutive:
/// `group` gives an entry's unit and `row` its row. Each new unit draws a random fold that still
/// has room (fold sizes are balanced to `order.len() / k` rows), and an empty fold is taken
/// when the units left are as many as the empty folds, so no fold is left empty while units
/// remain. `k` is taken in `1..=MAX_FOLDS`.
pub fn place<R>(
    order: &[R],
    group: impl Fn(&R) -> u32,
    row: impl Fn(&R) -> u32,
    k: usize,
    seed: u64,
) -> Vec<u8> {
    let k = fold_count(k);
    let n = order.len();
    let mut fold = vec![0u8; n];
    if n == 0 {
        return fold;
    }
    let mut remain = vec![0i64; k];
    let mut left = n as i64;
    for f in (0..k).rev() {
        remain[f] = left / (f as i64 + 1);
        left -= remain[f];
    }
    let mut units_left = 1 + order
        .windows(2)
        .filter(|p| group(&p[0]) != group(&p[1]))
        .count();
    let mut empty = vec![true; k];
    let mut empty_folds = k;
    let mut rng = ParkMiller::new(seed);
    let mut previous = group(&order[0]);
    let mut chosen = (rng.next() % k as u64) as usize;
    for (pos, o) in order.iter().enumerate() {
        let (current, i) = (group(o), row(o));
        let new_unit = previous != current;
        if new_unit {
            chosen = (rng.next() % k as u64) as usize;
            if remain.iter().any(|&r| r > 0) {
                while remain[chosen] <= 0 {
                    chosen = (rng.next() % k as u64) as usize;
                }
            }
        }
        if pos == 0 || new_unit {
            if units_left == empty_folds && !empty[chosen] {
                chosen = empty.iter().position(|&e| e).unwrap_or(chosen);
            }
            if empty[chosen] {
                empty[chosen] = false;
                empty_folds -= 1;
            }
            units_left -= 1;
        }
        fold[i as usize] = chosen as u8;
        remain[chosen] -= 1;
        previous = current;
    }
    fold
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hashed_maps_of_other_parameters_have_other_ids() {
        let a = HashedFolds {
            k: 3,
            seed: 7,
            mix: HashMix::Splitmix,
        };
        assert_eq!(
            a.id(),
            HashedFolds {
                k: 3,
                seed: 7,
                mix: HashMix::Splitmix
            }
            .id()
        );
        assert_ne!(a.id(), HashedFolds { seed: 8, ..a }.id());
        assert_ne!(a.id(), HashedFolds { k: 4, ..a }.id());
        assert_ne!(
            a.id(),
            HashedFolds {
                mix: HashMix::GoldenMul,
                ..a
            }
            .id()
        );
        assert_eq!(FoldMap::Hashed(a).id(), a.id());
    }

    #[test]
    fn fold_counts_outside_the_table_range_are_clamped() {
        for mix in [HashMix::Splitmix, HashMix::GoldenMul] {
            let zero = HashedFolds { k: 0, seed: 7, mix };
            assert!((0..1000u64).all(|u| zero.fold_of(u) == 0));
        }
        let order: Vec<(u32, u32)> = (0..2000u32).map(|i| (i, i)).collect();
        let fold = place(&order, |o| o.0, |o| o.1, 300, 7);
        let mut seen = vec![false; MAX_FOLDS];
        for &f in &fold {
            seen[usize::from(f)] = true;
        }
        assert!(
            seen.iter().all(|&s| s),
            "every one of the {MAX_FOLDS} folds is used"
        );
        assert_eq!(place(&order, |o| o.0, |o| o.1, 0, 7), vec![0u8; 2000]);
    }
}
