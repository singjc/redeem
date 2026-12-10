//! Opt-in task- and dataset-balanced TRAIN epoch order.
//!
//! The historical trainer consumes a uniform shuffle of every TRAIN record, so the per-epoch
//! task mix mirrors corpus composition. On corpora dominated by RT-only imports (the expanded
//! v4 corpus is ~99% RT-only by count) that starves the MS2, CCS and inverse lanes: the
//! 2026-12 production retrain saw 2.5x fewer MS2 and 13x fewer CCS records per epoch than the
//! teacher trained on the smaller library corpus.
//!
//! With `epoch_sampling` set, the records an epoch actually consumes are drawn instead:
//! 1. a task bucket by its configured share (`ms2`, `ccs`, `rt`; a record belongs to the first
//!    of MS2 > CCS > RT for which it carries a label, so mixed records count once; raw observed
//!    spectra with no other label join the MS2 bucket for the inverse lane),
//! 2. a dataset family within that bucket with probability proportional to
//!    `records_in_family ^ family_temperature` (1 = proportional, 0 = uniform),
//! 3. the next record of that family's private seeded shuffle (reshuffled when exhausted).
//!
//! Buckets with no TRAIN records are dropped and the remaining shares renormalised. Records
//! with fragments and CCS count as MS2, so CCS exposure also rises with the MS2 share.
//!
//! The order keeps the TRAIN partition's length, so the number of cycles per epoch is
//! unchanged; only the consumed prefix differs. `None` keeps the historical order exactly.

use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

use super::corpus::FoundationRecordProvenance;
use super::data::FoundationTrainingRecord;

/// Task shares and dataset temperature for the balanced epoch sampler.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct FoundationEpochSamplingConfig {
    /// Share of drawn records whose primary label is MS2 (non-empty fragments).
    pub ms2: f64,
    /// Share of drawn records whose primary label is CCS (no fragments, finite CCS).
    pub ccs: f64,
    /// Share of drawn records that carry only an RT label.
    pub rt: f64,
    /// Dataset-family weight exponent inside a bucket: `n_family ^ t`, `t` in `[0, 1]`.
    pub family_temperature: f64,
}

impl Default for FoundationEpochSamplingConfig {
    fn default() -> Self {
        Self {
            ms2: 0.5,
            ccs: 0.2,
            rt: 0.3,
            family_temperature: 0.5,
        }
    }
}

impl FoundationEpochSamplingConfig {
    pub fn validate(&self) -> Result<()> {
        for (name, value) in [("ms2", self.ms2), ("ccs", self.ccs), ("rt", self.rt)] {
            if !(value.is_finite() && value >= 0.0) {
                anyhow::bail!("epoch_sampling.{name} must be finite and non-negative");
            }
        }
        let total = self.ms2 + self.ccs + self.rt;
        if total <= 0.0 {
            anyhow::bail!("epoch_sampling task shares must not all be zero");
        }
        if !total.is_finite() {
            anyhow::bail!("epoch_sampling task shares must have a finite sum");
        }
        if !(0.0..=1.0).contains(&self.family_temperature) {
            anyhow::bail!("epoch_sampling.family_temperature must be in [0, 1]");
        }
        Ok(())
    }
}

/// Dataset family of a source id: `v4_pxd<digits>` for imported per-run sources, else the id
/// without a trailing `_<rt|ms2|ccs>_<16 hex>` per-run suffix, else the id itself.
pub fn source_family(source: &str) -> &str {
    if let Some(rest) = source.strip_prefix("v4_pxd") {
        let digits = rest.bytes().take_while(u8::is_ascii_digit).count();
        if digits > 0 {
            return &source[..6 + digits];
        }
    }
    for kind in ["_rt_", "_ms2_", "_ccs_"] {
        if let Some(pos) = source.rfind(kind) {
            let tail = &source[pos + kind.len()..];
            if tail.len() == 16 && tail.bytes().all(|b| b.is_ascii_hexdigit()) {
                return &source[..pos];
            }
        }
    }
    source
}

/// Task bucket of a record: 0 = MS2, 1 = CCS, 2 = RT-only, `None` = no supervised label.
/// Raw observed spectra without annotated fragments, CCS or RT (MSP-style inverse-only records)
/// fall into the MS2 bucket: they are sampled with the spectrum lanes but carry no forward-MS2
/// target, so the forward loss ignores them as it does in the historical order.
fn primary_bucket(record: &FoundationTrainingRecord) -> Option<usize> {
    if !record.fragments.is_empty() {
        return Some(0);
    }
    if record.ccs.is_some_and(f32::is_finite) {
        return Some(1);
    }
    let rt = &record.retention_time;
    if rt.normalized.is_some_and(f32::is_finite)
        || rt.harmonized.is_some_and(f32::is_finite)
        || rt.observed_seconds.is_some_and(f32::is_finite)
    {
        return Some(2);
    }
    (!record.observed_spectrum_peaks.is_empty()).then_some(0)
}

/// SplitMix64: small, dependency-free, deterministic.
struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn shuffle(&mut self, values: &mut [usize]) {
        for i in (1..values.len()).rev() {
            let j = (self.next_u64() % (i as u64 + 1)) as usize;
            values.swap(i, j);
        }
    }
}

/// Index of the first cumulative weight above `u * total`.
fn pick(cumulative: &[f64], u: f64) -> usize {
    let target = u * cumulative.last().copied().unwrap_or(0.0);
    cumulative
        .partition_point(|&c| c <= target)
        .min(cumulative.len() - 1)
}

struct Bucket {
    cumulative_family_weight: Vec<f64>,
    families: Vec<Vec<usize>>,
}

/// Precomputed TRAIN buckets for [`FoundationEpochSamplingConfig`].
pub struct FoundationEpochSampler {
    cumulative_bucket_weight: Vec<f64>,
    buckets: Vec<Bucket>,
    /// (bucket name, families, records) for the startup log.
    pub summary: Vec<(&'static str, usize, usize)>,
}

impl FoundationEpochSampler {
    pub fn new(
        config: &FoundationEpochSamplingConfig,
        train_indices: &[usize],
        records: &[FoundationTrainingRecord],
        provenance: &[FoundationRecordProvenance],
    ) -> Result<Self> {
        config.validate()?;
        let mut grouped: [BTreeMap<&str, Vec<usize>>; 3] = Default::default();
        for &index in train_indices {
            let record = records
                .get(index)
                .ok_or_else(|| anyhow::anyhow!("TRAIN index {index} is out of bounds"))?;
            let Some(bucket) = primary_bucket(record) else {
                continue;
            };
            let source = provenance.get(index).map_or("", |p| p.source_id.as_str());
            grouped[bucket]
                .entry(source_family(source))
                .or_default()
                .push(index);
        }
        let shares = [config.ms2, config.ccs, config.rt];
        let names = ["ms2", "ccs", "rt"];
        let mut cumulative_bucket_weight = Vec::new();
        let mut buckets = Vec::new();
        let mut summary = Vec::new();
        let mut total = 0.0;
        for (bucket, families) in grouped.into_iter().enumerate() {
            let records_in_bucket: usize = families.values().map(Vec::len).sum();
            summary.push((names[bucket], families.len(), records_in_bucket));
            if families.is_empty() || shares[bucket] <= 0.0 {
                continue;
            }
            let mut acc = 0.0;
            let mut cumulative_family_weight = Vec::with_capacity(families.len());
            let mut members = Vec::with_capacity(families.len());
            for (_, indices) in families {
                acc += (indices.len() as f64).powf(config.family_temperature);
                cumulative_family_weight.push(acc);
                members.push(indices);
            }
            total += shares[bucket];
            cumulative_bucket_weight.push(total);
            buckets.push(Bucket {
                cumulative_family_weight,
                families: members,
            });
        }
        anyhow::ensure!(
            !buckets.is_empty(),
            "epoch_sampling found no TRAIN records in any bucket with a positive share"
        );
        Ok(Self {
            cumulative_bucket_weight,
            buckets,
            summary,
        })
    }

    /// Overwrite the first `needed` entries of `order` with balanced draws (seeded by `seed`).
    /// Entries past `needed` are left as they are; the trainer never consumes them.
    pub fn fill(&self, order: &mut [usize], needed: usize, seed: u64) {
        let mut rng = Rng(seed);
        // Per-family private shuffles, materialised lazily on first use.
        let mut queues: Vec<Vec<Option<(Vec<usize>, usize)>>> = self
            .buckets
            .iter()
            .map(|b| vec![None; b.families.len()])
            .collect();
        for slot in order.iter_mut().take(needed) {
            let b = pick(&self.cumulative_bucket_weight, rng.unit());
            let bucket = &self.buckets[b];
            let f = pick(&bucket.cumulative_family_weight, rng.unit());
            let queue = queues[b][f].get_or_insert_with(|| (Vec::new(), 0));
            if queue.1 >= queue.0.len() {
                queue.0 = bucket.families[f].clone();
                rng.shuffle(&mut queue.0);
                queue.1 = 0;
            }
            *slot = queue.0[queue.1];
            queue.1 += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::data::{FragmentTarget, RetentionTimeLabels, TrainingContext};
    use super::super::featurize::PeptidoformInput;
    use super::*;

    fn record(kind: usize) -> FoundationTrainingRecord {
        FoundationTrainingRecord {
            peptidoform: PeptidoformInput::unmodified("PEPTIDEK"),
            retention_time: RetentionTimeLabels {
                normalized: Some(10.0),
                ..Default::default()
            },
            ccs: (kind == 1).then_some(400.0),
            fragments: if kind == 0 {
                vec![FragmentTarget {
                    cleavage_index: 1,
                    channel: 0,
                    intensity: 1.0,
                    product_mz: None,
                }]
            } else {
                Vec::new()
            },
            observed_spectrum_peaks: Vec::new(),
            context: TrainingContext {
                charge: Some(2),
                ..Default::default()
            },
            run_id: None,
        }
    }

    /// 9,000 RT-only records in one big family and 100 in a small one, 600 MS2, 300 CCS.
    fn corpus() -> (
        Vec<FoundationTrainingRecord>,
        Vec<FoundationRecordProvenance>,
    ) {
        let mut records = Vec::new();
        let mut provenance = Vec::new();
        let mut push = |kind: usize, source: &str| {
            provenance.push(FoundationRecordProvenance {
                source_index: 0,
                source_id: source.to_string(),
                source_record_index: records.len(),
            });
            records.push(record(kind));
        };
        for i in 0..9_000 {
            push(2, &format!("v4_pxd000001_rt_{:016x}", i % 50));
        }
        for _ in 0..100 {
            push(2, "small_library");
        }
        for _ in 0..600 {
            push(0, "v4_pxd000002_ms2_0123456789abcdef");
        }
        for _ in 0..300 {
            push(1, "ccs_library");
        }
        (records, provenance)
    }

    #[test]
    fn families_strip_per_run_suffixes() {
        assert_eq!(
            source_family("v4_pxd030983_rt_0123456789abcdef"),
            "v4_pxd030983"
        );
        assert_eq!(
            source_family("v4_pxd004732_rt_maxquant_evidence_native_00212c91795bbbf3"),
            "v4_pxd004732"
        );
        assert_eq!(source_family("lib_ms2_0123456789abcdef"), "lib");
        assert_eq!(source_family("pxd058337_15spd_gpf"), "pxd058337_15spd_gpf");
    }

    #[test]
    fn draws_follow_task_shares_and_family_temperature() -> Result<()> {
        let (records, provenance) = corpus();
        let train: Vec<usize> = (0..records.len()).collect();
        let config = FoundationEpochSamplingConfig {
            ms2: 0.5,
            ccs: 0.2,
            rt: 0.3,
            family_temperature: 0.0,
        };
        let sampler = FoundationEpochSampler::new(&config, &train, &records, &provenance)?;
        assert_eq!(
            sampler.summary,
            vec![("ms2", 1, 600), ("ccs", 1, 300), ("rt", 2, 9_100)]
        );
        let mut order = train.clone();
        sampler.fill(&mut order, 6_000, 7);
        let drawn = &order[..6_000];
        let share = |kind: usize| {
            drawn
                .iter()
                .filter(|&&i| primary_bucket(&records[i]) == Some(kind))
                .count() as f64
                / 6_000.0
        };
        assert!((share(0) - 0.5).abs() < 0.03, "ms2 {}", share(0));
        assert!((share(1) - 0.2).abs() < 0.03, "ccs {}", share(1));
        // Temperature 0: the 100-record library gets half of the RT draws.
        let small = drawn
            .iter()
            .filter(|&&i| (9_000..9_100).contains(&i))
            .count() as f64;
        assert!(
            (small / (0.3 * 6_000.0) - 0.5).abs() < 0.06,
            "small {small}"
        );
        // The untouched tail is preserved.
        assert_eq!(&order[6_000..], &train[6_000..]);
        // Deterministic for a seed, different across seeds.
        let mut again = train.clone();
        sampler.fill(&mut again, 6_000, 7);
        assert_eq!(order, again);
        let mut other = train.clone();
        sampler.fill(&mut other, 6_000, 8);
        assert_ne!(order, other);
        Ok(())
    }

    #[test]
    fn proportional_temperature_and_family_cycling() -> Result<()> {
        let (records, provenance) = corpus();
        let train: Vec<usize> = (0..records.len()).collect();
        let config = FoundationEpochSamplingConfig {
            ms2: 0.0,
            ccs: 1.0,
            rt: 0.0,
            family_temperature: 1.0,
        };
        let sampler = FoundationEpochSampler::new(&config, &train, &records, &provenance)?;
        let mut order = train.clone();
        sampler.fill(&mut order, 900, 1);
        // Only CCS records; 900 draws over 300 records cycle each record exactly 3 times.
        let mut counts = BTreeMap::new();
        for &i in &order[..900] {
            assert!((9_700..10_000).contains(&i));
            *counts.entry(i).or_insert(0) += 1;
        }
        assert_eq!(counts.len(), 300);
        assert!(counts.values().all(|&c| c == 3));
        Ok(())
    }

    #[test]
    fn raw_spectrum_records_stay_eligible() {
        use super::super::data::ObservedSpectrumPeak;
        let mut raw = record(2);
        raw.retention_time = RetentionTimeLabels::default();
        assert_eq!(primary_bucket(&raw), None);
        raw.observed_spectrum_peaks = vec![ObservedSpectrumPeak {
            mz: 500.0,
            intensity: 1.0,
        }];
        assert_eq!(primary_bucket(&raw), Some(0));
        // A labelled record keeps its forward bucket even when it also has peaks.
        let mut rt = record(2);
        rt.observed_spectrum_peaks = raw.observed_spectrum_peaks.clone();
        assert_eq!(primary_bucket(&rt), Some(2));
    }

    #[test]
    fn invalid_configs_are_rejected() {
        let ok = FoundationEpochSamplingConfig::default();
        assert!(ok.validate().is_ok());
        for bad in [
            FoundationEpochSamplingConfig {
                ms2: -1.0,
                ..ok.clone()
            },
            FoundationEpochSamplingConfig {
                ms2: 0.0,
                ccs: 0.0,
                rt: 0.0,
                ..ok.clone()
            },
            FoundationEpochSamplingConfig {
                family_temperature: 1.5,
                ..ok.clone()
            },
            FoundationEpochSamplingConfig {
                rt: f64::NAN,
                ..ok.clone()
            },
            FoundationEpochSamplingConfig {
                ms2: 1e308,
                ccs: 1e308,
                rt: 0.0,
                ..ok.clone()
            },
        ] {
            assert!(bad.validate().is_err(), "{bad:?}");
        }
        let parsed: FoundationEpochSamplingConfig =
            serde_yaml::from_str("ms2: 0.6\nccs: 0.1").unwrap();
        assert_eq!(parsed.rt, 0.3);
        assert!(serde_yaml::from_str::<FoundationEpochSamplingConfig>("msx: 1").is_err());
    }
}
