//! Seeded samples of training rows by unit: every row of a unit is kept or dropped together,
//! and the sample is the same whatever the order its rows arrive in.

use crate::learn::hash::{splitmix64, SPLITMIX_GOLDEN};

/// A sample of at most `cap` items that keeps or drops whole units: an item is kept while the
/// top `level` bits of its unit's [`sample_hash`] are zero, and `level` rises until the kept
/// items fit, so the sample does not depend on the order items arrive in. `into_items` returns
/// the kept items sorted by key.
pub struct TrainingSample<K, T> {
    cap: usize,
    seed: u64,
    level: u32,
    seen: usize,
    items: Vec<(K, u64, T)>,
}

impl<K: Ord, T> TrainingSample<K, T> {
    pub fn new(cap: usize, seed: u64) -> Self {
        Self {
            cap: cap.max(1),
            seed,
            level: 0,
            seen: 0,
            items: Vec::new(),
        }
    }

    fn kept(seed: u64, unit: u64, level: u32) -> bool {
        level == 0 || sample_hash(unit, seed) >> (64 - level) == 0
    }

    pub fn wants(&self, unit: u64) -> bool {
        Self::kept(self.seed, unit, self.level)
    }

    pub fn skip(&mut self) {
        self.seen += 1;
    }

    pub fn push(&mut self, key: K, unit: u64, item: T) {
        self.seen += 1;
        if !Self::kept(self.seed, unit, self.level) {
            return;
        }
        self.items.push((key, unit, item));
        while self.items.len() > self.cap && self.level < 63 {
            self.level += 1;
            let (seed, level) = (self.seed, self.level);
            self.items.retain(|(_, u, _)| Self::kept(seed, *u, level));
        }
    }

    pub fn stats(&self) -> (usize, usize, f64) {
        (self.seen, self.items.len(), 0.5f64.powi(self.level as i32))
    }

    pub fn into_items(self) -> Vec<T> {
        let mut items = self.items;
        items.sort_by(|a, b| a.0.cmp(&b.0));
        items.into_iter().map(|(_, _, t)| t).collect()
    }
}

/// Seeded SplitMix64 hash of a sampling unit.
pub fn sample_hash(unit: u64, seed: u64) -> u64 {
    splitmix64(seed ^ 0x5bd1_e995_7a4f_3c21 ^ unit.wrapping_mul(SPLITMIX_GOLDEN))
}
