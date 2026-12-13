//! TRAIN-fit per-source CCS label alignment.
//!
//! CCS sources disagree on absolute scale: on shared peptidoform/charge identities, direct-CCS
//! tables and libraries whose CCS is derived from 1/K0 differ by up to ~2% from each other,
//! which is as large as the model's error. Some sources also republish another source's values
//! (identical CCS on every shared identity), which double-weights those identities.
//!
//! [`fit_ccs_source_alignment`] works on TRAIN records only:
//! 1. Exact duplicates: when a later source (configuration order) carries the same CCS value as
//!    an earlier source for the same identity, the later record's CCS label is dropped.
//!    A source that republishes at least half of another's labels joins its alignment group
//!    (they are one measurement frame and share an offset).
//! 2. Scale: per group and identity the mean log CCS; then alternating medians (median polish)
//!    fit `log ccs[g, i] = offset[g] + identity[i]` over identities seen in at least two groups.
//!    Groups with fewer than `min_shared_identities` shared identities keep offset 0.
//! 3. Anchor: offsets are centred on their TRAIN-record-weighted mean over aligned sources, so
//!    the corpus-wide mean log CCS of those sources is unchanged.
//!
//! [`CcsSourceAlignment::apply`] divides every CCS label of an aligned source (all partitions,
//! so Validation targets are in the same frame) by `exp(offset)` and removes the duplicate TRAIN
//! labels. Call it before target normalization is resolved.

use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;

use super::corpus::FoundationRecordProvenance;
use super::data::FoundationTrainingRecord;
use super::mobility_consensus::peptidoform_charge_key;

const ITERATIONS: usize = 20;

/// Fitted alignment for one CCS source.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct CcsSourceFit {
    /// TRAIN records with a CCS label before duplicate removal.
    pub train_ccs_records: usize,
    /// TRAIN CCS labels dropped as exact duplicates of an earlier source.
    pub duplicate_records: usize,
    /// Alignment group: the first source (configuration order) of the sources this one shares
    /// an offset with (itself unless it republishes, or is republished by, another source).
    pub group: String,
    /// Identities the source's group shares with other groups (after duplicate removal).
    pub shared_identities: usize,
    /// Fitted log offset (0 when not aligned). Labels are divided by `exp(offset)`.
    pub offset: f64,
    /// Whether the source had enough shared identities to be aligned.
    pub aligned: bool,
}

impl CcsSourceFit {
    /// Multiplicative factor applied to this source's CCS labels.
    pub fn scale(&self) -> f64 {
        (-self.offset).exp()
    }
}

/// Per-source CCS label alignment fitted on TRAIN.
#[derive(Debug, Clone, Default)]
pub struct CcsSourceAlignment {
    pub sources: BTreeMap<String, CcsSourceFit>,
    duplicate_indices: Vec<usize>,
}

fn ccs_label(record: &FoundationTrainingRecord) -> Option<f32> {
    record
        .ccs
        .filter(|v| v.is_finite() && *v > 0.0)
        .filter(|_| record.context.charge.is_some())
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    let n = values.len();
    if n == 0 {
        return 0.0;
    }
    if n % 2 == 1 {
        values[n / 2]
    } else {
        0.5 * (values[n / 2 - 1] + values[n / 2])
    }
}

/// Fit the alignment on `train_indices`. `provenance` is index-aligned with `records`; source
/// order (for duplicate precedence) is the order of first appearance in `train_indices` after
/// sorting by record index, i.e. corpus configuration order.
pub fn fit_ccs_source_alignment(
    records: &[FoundationTrainingRecord],
    provenance: &[FoundationRecordProvenance],
    train_indices: &[usize],
    min_shared_identities: usize,
) -> CcsSourceAlignment {
    let mut indices: Vec<usize> = train_indices
        .iter()
        .copied()
        .filter(|&i| ccs_label(&records[i]).is_some())
        .collect();
    indices.sort_unstable();

    let mut sources: BTreeMap<String, CcsSourceFit> = BTreeMap::new();
    // identity -> [(source slot in config order, CCS bits)] of the labels kept so far.
    let mut kept_values: HashMap<String, Vec<(usize, u32)>> = HashMap::new();
    let mut duplicate_indices = Vec::new();
    // (later slot, earlier slot) -> duplicate labels.
    let mut duplicate_pairs: BTreeMap<(usize, usize), usize> = BTreeMap::new();
    let mut kept: Vec<(usize, String, f64)> = Vec::new();
    let mut source_names: Vec<String> = Vec::new();
    let mut source_slot: HashMap<String, usize> = HashMap::new();
    for &i in &indices {
        let ccs = ccs_label(&records[i]).expect("filtered");
        let source = &provenance[i].source_id;
        let slot = *source_slot.entry(source.clone()).or_insert_with(|| {
            source_names.push(source.clone());
            source_names.len() - 1
        });
        let fit = sources.entry(source.clone()).or_default();
        fit.train_ccs_records += 1;
        let identity = peptidoform_charge_key(&records[i]);
        let values = kept_values.entry(identity.clone()).or_default();
        if let Some(&(earlier, _)) = values
            .iter()
            .find(|&&(other, bits)| other < slot && bits == ccs.to_bits())
        {
            fit.duplicate_records += 1;
            duplicate_indices.push(i);
            *duplicate_pairs.entry((slot, earlier)).or_default() += 1;
            continue;
        }
        values.push((slot, ccs.to_bits()));
        kept.push((slot, identity, f64::from(ccs).ln()));
    }
    drop(kept_values);

    // A source republishing at least half of another's labels is the same measurement frame:
    // the two share one offset (otherwise their disjoint remaining identities would split them).
    let n = source_names.len();
    let records_of = |slot: usize| sources[&source_names[slot]].train_ccs_records;
    let mut group: Vec<usize> = (0..n).collect();
    fn root(group: &mut [usize], mut g: usize) -> usize {
        while group[g] != g {
            group[g] = group[group[g]];
            g = group[g];
        }
        g
    }
    for (&(later, earlier), &count) in &duplicate_pairs {
        if 2 * count >= records_of(later).min(records_of(earlier)) {
            let (a, b) = (root(&mut group, later), root(&mut group, earlier));
            group[a.max(b)] = a.min(b);
        }
    }
    let group: Vec<usize> = (0..n).map(|s| root(&mut group, s)).collect();

    // (identity, group) -> (sum log ccs, count); identities observed in at least two groups.
    let mut cells: BTreeMap<(String, usize), (f64, usize)> = BTreeMap::new();
    for (slot, identity, log_ccs) in kept {
        let cell = cells.entry((identity, group[slot])).or_insert((0.0, 0));
        cell.0 += log_ccs;
        cell.1 += 1;
    }
    let mut by_identity: BTreeMap<&str, Vec<(usize, f64)>> = BTreeMap::new();
    for ((identity, g), (sum, count)) in &cells {
        by_identity
            .entry(identity.as_str())
            .or_default()
            .push((*g, sum / *count as f64));
    }
    by_identity.retain(|_, obs| obs.len() >= 2);
    let mut shared = vec![0usize; n];
    for obs in by_identity.values() {
        for &(g, _) in obs {
            shared[g] += 1;
        }
    }
    let aligned: Vec<bool> = (0..n)
        .map(|g| group[g] == g && shared[g] >= min_shared_identities)
        .collect();
    let mut weight = vec![0f64; n];
    for s in 0..n {
        weight[group[s]] += records_of(s) as f64;
    }

    let mut offset = vec![0f64; n];
    for _ in 0..ITERATIONS {
        let mut residuals: Vec<Vec<f64>> = vec![Vec::new(); n];
        for obs in by_identity.values() {
            let mut centred: Vec<f64> = obs.iter().map(|&(g, v)| v - offset[g]).collect();
            let level = median(&mut centred);
            for &(g, v) in obs {
                if aligned[g] {
                    residuals[g].push(v - level);
                }
            }
        }
        for (g, r) in residuals.iter_mut().enumerate() {
            if aligned[g] {
                offset[g] = median(r);
            }
        }
        // Anchor on the TRAIN-record-weighted mean offset of the aligned groups.
        let (num, den) = (0..n)
            .filter(|&g| aligned[g])
            .fold((0.0, 0.0), |(a, b), g| {
                (a + weight[g] * offset[g], b + weight[g])
            });
        if den > 0.0 {
            let anchor = num / den;
            for g in (0..n).filter(|&g| aligned[g]) {
                offset[g] -= anchor;
            }
        }
    }
    for (s, name) in source_names.iter().enumerate() {
        let g = group[s];
        let fit = sources.get_mut(name).expect("source fit");
        fit.group = source_names[g].clone();
        fit.shared_identities = shared[g];
        fit.aligned = aligned[g];
        fit.offset = offset[g];
    }
    CcsSourceAlignment {
        sources,
        duplicate_indices,
    }
}

impl CcsSourceAlignment {
    /// Rescale CCS labels of aligned sources (every record) and drop duplicate TRAIN labels.
    /// Returns the number of rescaled labels.
    pub fn apply(
        &self,
        records: &mut [FoundationTrainingRecord],
        provenance: &[FoundationRecordProvenance],
    ) -> usize {
        for &i in &self.duplicate_indices {
            records[i].ccs = None;
        }
        let scales: BTreeMap<String, f64> = self
            .sources
            .iter()
            .filter(|(_, f)| f.aligned)
            .map(|(name, f)| (name.clone(), f.scale()))
            .collect();
        rescale_ccs_labels(records, provenance, &scales)
    }

    /// TRAIN CCS labels removed as duplicates.
    pub fn duplicate_records(&self) -> usize {
        self.duplicate_indices.len()
    }

    /// Per-source scales of aligned sources from a `ccs_source_alignment.tsv` (see
    /// [`Self::to_tsv`]), e.g. to score a checkpoint against the labels it was trained on.
    pub fn read_scales_tsv(text: &str) -> anyhow::Result<BTreeMap<String, f64>> {
        let mut lines = text.lines();
        let header: Vec<&str> = lines.next().unwrap_or_default().split('\t').collect();
        let col = |name: &str| {
            header
                .iter()
                .position(|h| *h == name)
                .ok_or_else(|| anyhow::anyhow!("ccs alignment table is missing column '{name}'"))
        };
        let (source, aligned, scale) = (col("source")?, col("aligned")?, col("scale")?);
        let mut out = BTreeMap::new();
        for line in lines.filter(|l| !l.trim().is_empty()) {
            let fields: Vec<&str> = line.split('\t').collect();
            let get = |i: usize| fields.get(i).copied().unwrap_or("");
            if get(aligned) != "1" {
                continue;
            }
            let value: f64 = get(scale).parse()?;
            anyhow::ensure!(value.is_finite() && value > 0.0, "bad scale {value}");
            out.insert(get(source).to_owned(), value);
        }
        Ok(out)
    }
}

/// Multiply the CCS label of every record whose source is in `scales`. Returns the count.
pub fn rescale_ccs_labels(
    records: &mut [FoundationTrainingRecord],
    provenance: &[FoundationRecordProvenance],
    scales: &BTreeMap<String, f64>,
) -> usize {
    let mut rescaled = 0;
    for (record, origin) in records.iter_mut().zip(provenance) {
        let Some(&scale) = scales.get(&origin.source_id) else {
            continue;
        };
        if let Some(ccs) = record.ccs.as_mut().filter(|v| v.is_finite()) {
            *ccs = (f64::from(*ccs) * scale) as f32;
            rescaled += 1;
        }
    }
    rescaled
}

impl CcsSourceAlignment {
    /// `ccs_source_alignment.tsv`: one row per CCS source.
    pub fn to_tsv(&self) -> String {
        let mut out = String::from(
            "source\tgroup\ttrain_ccs_records\tduplicate_records\tshared_identities\taligned\toffset_pct\tscale\n",
        );
        for (name, fit) in &self.sources {
            let _ = writeln!(
                out,
                "{name}\t{}\t{}\t{}\t{}\t{}\t{:.4}\t{:.6}",
                fit.group,
                fit.train_ccs_records,
                fit.duplicate_records,
                fit.shared_identities,
                u8::from(fit.aligned),
                100.0 * fit.offset.exp_m1(),
                fit.scale()
            );
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::foundation::PeptidoformInput;

    fn record(sequence: &str, charge: i32, ccs: f32) -> FoundationTrainingRecord {
        let mut r = FoundationTrainingRecord {
            peptidoform: PeptidoformInput::unmodified(sequence),
            retention_time: Default::default(),
            ccs: Some(ccs),
            fragments: Vec::new(),
            observed_spectrum_peaks: Vec::new(),
            context: Default::default(),
            run_id: None,
        };
        r.context.charge = Some(charge);
        r
    }

    fn origin(source: &str, i: usize) -> FoundationRecordProvenance {
        FoundationRecordProvenance {
            source_index: 0,
            source_id: source.to_string(),
            source_record_index: i,
        }
    }

    #[test]
    fn offsets_duplicates_and_anchor() {
        // Source a reads 2% high and b 1% high of the truth; c republishes a's values. Each
        // identity appears in all three; d has one shared identity only and stays unaligned.
        let peptides = ["PEPTIDEK", "AAAAK", "LLLLR", "GGGGK", "VVVVR", "SSSSK"];
        let mut records = Vec::new();
        let mut provenance = Vec::new();
        for (k, p) in peptides.iter().enumerate() {
            let truth = 400.0 + 10.0 * k as f32;
            for (source, factor) in [("a", 1.02f32), ("b", 1.01), ("c", 1.02)] {
                provenance.push(origin(source, k));
                records.push(record(p, 2, truth * factor));
            }
        }
        provenance.push(origin("d", 0));
        records.push(record("PEPTIDEK", 2, 390.0));
        provenance.push(origin("d", 1));
        records.push(record("NOTSHAREDK", 2, 500.0));
        let train: Vec<usize> = (0..records.len()).collect();
        let fit = fit_ccs_source_alignment(&records, &provenance, &train, 3);

        assert_eq!(fit.sources["c"].duplicate_records, 6);
        assert_eq!(fit.duplicate_records(), 6);
        assert_eq!(fit.sources["c"].group, "a");
        assert_eq!(fit.sources["b"].group, "b");
        assert!(fit.sources["a"].aligned && fit.sources["b"].aligned);
        assert!(!fit.sources["d"].aligned, "one shared identity");
        // The anchor weights groups by TRAIN CCS records: a+c (12) against b (6).
        let (oa, ob) = (fit.sources["a"].offset, fit.sources["b"].offset);
        assert!((oa - ob - (1.02f64 / 1.01).ln()).abs() < 1e-6, "{oa} {ob}");
        assert!((2.0 * oa + ob).abs() < 1e-9);

        let before_d = records[18].ccs;
        let rescaled = fit.apply(&mut records, &provenance);
        assert_eq!(rescaled, 12, "a and b labels; c dropped, d unaligned");
        for k in 0..peptides.len() {
            let (a, b, c) = (&records[3 * k], &records[3 * k + 1], &records[3 * k + 2]);
            assert!((a.ccs.unwrap() - b.ccs.unwrap()).abs() < 1e-3);
            assert_eq!(c.ccs, None);
        }
        assert_eq!(records[18].ccs, before_d);
        let tsv = fit.to_tsv();
        assert_eq!(tsv.lines().count(), 5);
        let scales = CcsSourceAlignment::read_scales_tsv(&tsv).unwrap();
        assert_eq!(scales.keys().collect::<Vec<_>>(), ["a", "b", "c"]);
        assert_eq!(scales["c"], scales["a"], "c republishes a: one frame");
        assert!((scales["a"] - fit.sources["a"].scale()).abs() < 1e-6);
        assert!(CcsSourceAlignment::read_scales_tsv("source\tscale\n").is_err());
    }

    #[test]
    fn validation_records_are_rescaled_but_never_fit_or_dropped() {
        let mut records = vec![
            record("PEPTIDEK", 2, 404.0),
            record("PEPTIDEK", 2, 400.0),
            record("AAAAK", 2, 303.0),
            record("AAAAK", 2, 300.0),
            // Validation: a duplicate value of an earlier source and a wild outlier.
            record("AAAAK", 2, 303.0),
            record("LLLLR", 2, 9999.0),
        ];
        let provenance: Vec<_> = ["a", "b", "a", "b", "b", "a"]
            .iter()
            .enumerate()
            .map(|(i, s)| origin(s, i))
            .collect();
        let fit = fit_ccs_source_alignment(&records, &provenance, &[0, 1, 2, 3], 2);
        assert_eq!(fit.duplicate_records(), 0);
        fit.apply(&mut records, &provenance);
        assert!(records[4].ccs.is_some());
        let scale_a = fit.sources["a"].scale();
        assert!((records[5].ccs.unwrap() as f64 - 9999.0 * scale_a).abs() < 0.1);
    }
}
