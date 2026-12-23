//! Reproducible benchmark manifests for peptide-foundation experiments.
//!
//! A split is only scientifically useful if it can be materialized, audited,
//! and reused without silently changing when source tables or loader behavior
//! change. This module stores stable per-record fingerprints alongside the
//! deterministic split assignment and validates them before reuse.

use super::data::TrainingRecord;
use super::dataset::canonical_peptidoform_label;
use super::split::{
    split_foundation_record_indices, split_group_key, SplitConfig, SplitIndices, SplitMode,
    SplitSummary,
};
use anyhow::{anyhow, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};

/// Current on-disk benchmark-manifest format.
pub const BENCHMARK_MANIFEST_VERSION: u32 = 1;

/// Train/validation/test assignment stored in a benchmark manifest.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Partition {
    /// Optimization partition.
    Train,
    /// Hyperparameter/model-selection partition.
    Validation,
    /// Final held-out evaluation partition.
    Test,
}

impl Partition {
    fn as_str(self) -> &'static str {
        match self {
            Self::Train => "train",
            Self::Validation => "validation",
            Self::Test => "test",
        }
    }

    fn parse(value: &str) -> Result<Self> {
        match value {
            "train" => Ok(Self::Train),
            "validation" => Ok(Self::Validation),
            "test" => Ok(Self::Test),
            other => Err(anyhow!("unknown foundation partition '{other}'")),
        }
    }
}

/// One materialized record assignment.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BenchmarkEntry {
    /// Original index in the loaded record collection.
    pub record_index: usize,
    /// Stable fingerprint over peptidoform, labels, context, and fragments.
    pub record_fingerprint: u64,
    /// Assigned partition.
    pub partition: Partition,
    /// Human-readable split identity for audit/debugging.
    pub identity_key: String,
    /// Naked peptide sequence retained for convenient leakage audits.
    pub sequence: String,
    /// Canonical peptidoform label retained for convenient leakage audits.
    pub peptidoform: String,
}

/// Reusable deterministic benchmark definition.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BenchmarkManifest {
    /// On-disk format version.
    pub format_version: u32,
    /// Stable content fingerprint over the selected record collection.
    pub dataset_fingerprint: u64,
    /// Number of records in the complete source collection.
    pub source_records: usize,
    /// Number of records selected into this benchmark.
    pub selected_records: usize,
    /// Whether the benchmark intentionally excludes unmodified records.
    pub modified_only: bool,
    /// Whether mixed PTM-family records were excluded so each selected record
    /// belongs to one canonical modification family.
    pub single_modification_family_only: bool,
    /// Modified source records excluded because they contain more than one
    /// distinct canonical PTM family.
    pub excluded_mixed_family_records: usize,
    /// Split parameters used to create the assignment.
    pub split_config: SplitConfig,
    /// Realized partition/group counts.
    pub summary: SplitSummary,
    /// Materialized assignments.
    pub entries: Vec<BenchmarkEntry>,
}

impl BenchmarkManifest {
    /// Stable fingerprint over the exact split configuration and every
    /// materialized record-to-partition assignment. Unlike
    /// `dataset_fingerprint`, this changes when partition assignments change.
    pub fn manifest_fingerprint(&self) -> u64 {
        let mut hash = StableFnv64::new();
        hash.u32(self.format_version);
        hash.u64(self.dataset_fingerprint);
        hash.usize(self.source_records);
        hash.usize(self.selected_records);
        hash.bytes(&[u8::from(self.modified_only)]);
        hash.bytes(&[u8::from(self.single_modification_family_only)]);
        hash.usize(self.excluded_mixed_family_records);
        hash.str(split_mode_name(self.split_config.mode));
        hash.u64(self.split_config.validation_fraction.to_bits());
        hash.u64(self.split_config.test_fraction.to_bits());
        hash.u64(self.split_config.seed);
        let mut entries: Vec<&BenchmarkEntry> = self.entries.iter().collect();
        entries.sort_by_key(|entry| entry.record_index);
        for entry in entries {
            hash.usize(entry.record_index);
            hash.u64(entry.record_fingerprint);
            hash.bytes(&[match entry.partition {
                Partition::Train => 0,
                Partition::Validation => 1,
                Partition::Test => 2,
            }]);
            hash.str(&entry.identity_key);
        }
        hash.finish()
    }

    /// Return original record indices assigned to one partition.
    pub fn partition_indices(&self, partition: Partition) -> Vec<usize> {
        self.entries
            .iter()
            .filter(|entry| entry.partition == partition)
            .map(|entry| entry.record_index)
            .collect()
    }

    /// Write the manifest as an auditable line-oriented TSV.
    pub fn write_tsv<P: AsRef<Path>>(&self, path: P) -> Result<()> {
        let path = path.as_ref();
        let file = File::create(path)
            .with_context(|| format!("failed to create foundation benchmark {:?}", path))?;
        let mut writer = BufWriter::new(file);
        writeln!(
            writer,
            "# foundation_benchmark_manifest_version={}",
            self.format_version
        )?;
        writeln!(
            writer,
            "# dataset_fingerprint=fnv1a64:{:016x}",
            self.dataset_fingerprint
        )?;
        writeln!(writer, "# source_records={}", self.source_records)?;
        writeln!(writer, "# selected_records={}", self.selected_records)?;
        writeln!(writer, "# modified_only={}", self.modified_only)?;
        writeln!(
            writer,
            "# single_modification_family_only={}",
            self.single_modification_family_only
        )?;
        writeln!(
            writer,
            "# excluded_mixed_family_records={}",
            self.excluded_mixed_family_records
        )?;
        writeln!(
            writer,
            "# split_mode={}",
            split_mode_name(self.split_config.mode)
        )?;
        writeln!(
            writer,
            "# validation_fraction={}",
            round_trip_f64(self.split_config.validation_fraction)
        )?;
        writeln!(
            writer,
            "# test_fraction={}",
            round_trip_f64(self.split_config.test_fraction)
        )?;
        writeln!(writer, "# seed={}", self.split_config.seed)?;
        writeln!(writer, "# total_groups={}", self.summary.total_groups)?;
        writeln!(writer, "# train_records={}", self.summary.train_records)?;
        writeln!(
            writer,
            "# validation_records={}",
            self.summary.validation_records
        )?;
        writeln!(writer, "# test_records={}", self.summary.test_records)?;
        writeln!(writer, "# train_groups={}", self.summary.train_groups)?;
        writeln!(
            writer,
            "# validation_groups={}",
            self.summary.validation_groups
        )?;
        writeln!(writer, "# test_groups={}", self.summary.test_groups)?;
        writeln!(
            writer,
            "record_index\trecord_fingerprint\tpartition\tidentity_key\tsequence\tpeptidoform"
        )?;
        for entry in &self.entries {
            writeln!(
                writer,
                "{}\t{:016x}\t{}\t{}\t{}\t{}",
                entry.record_index,
                entry.record_fingerprint,
                entry.partition.as_str(),
                escape_tsv(&entry.identity_key),
                escape_tsv(&entry.sequence),
                escape_tsv(&entry.peptidoform),
            )?;
        }
        writer.flush()?;
        Ok(())
    }

    /// Read a manifest previously written by [`Self::write_tsv`].
    pub fn read_tsv<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path = path.as_ref();
        let file = File::open(path)
            .with_context(|| format!("failed to open foundation benchmark {:?}", path))?;
        let reader = BufReader::new(file);
        let mut metadata = BTreeMap::<String, String>::new();
        let mut entries = Vec::<BenchmarkEntry>::new();
        let mut saw_header = false;

        for line in reader.lines() {
            let line = line?;
            if let Some(comment) = line.strip_prefix("# ") {
                if let Some((key, value)) = comment.split_once('=') {
                    metadata.insert(key.to_string(), value.to_string());
                }
                continue;
            }
            if line.trim().is_empty() {
                continue;
            }
            if !saw_header {
                let expected = "record_index\trecord_fingerprint\tpartition\tidentity_key\tsequence\tpeptidoform";
                if line != expected {
                    return Err(anyhow!(
                        "unexpected foundation benchmark TSV header: '{line}'"
                    ));
                }
                saw_header = true;
                continue;
            }
            let fields: Vec<&str> = line.split('\t').collect();
            if fields.len() != 6 {
                return Err(anyhow!(
                    "foundation benchmark row has {} columns, expected 6",
                    fields.len()
                ));
            }
            entries.push(BenchmarkEntry {
                record_index: fields[0].parse()?,
                record_fingerprint: u64::from_str_radix(fields[1], 16)?,
                partition: Partition::parse(fields[2])?,
                identity_key: unescape_tsv(fields[3])?,
                sequence: unescape_tsv(fields[4])?,
                peptidoform: unescape_tsv(fields[5])?,
            });
        }

        let format_version: u32 =
            required_meta(&metadata, "foundation_benchmark_manifest_version")?.parse()?;
        let fingerprint = required_meta(&metadata, "dataset_fingerprint")?
            .strip_prefix("fnv1a64:")
            .ok_or_else(|| anyhow!("unsupported dataset fingerprint encoding"))?;
        let split_config = SplitConfig {
            mode: parse_split_mode(required_meta(&metadata, "split_mode")?)?,
            validation_fraction: required_meta(&metadata, "validation_fraction")?.parse()?,
            test_fraction: required_meta(&metadata, "test_fraction")?.parse()?,
            seed: required_meta(&metadata, "seed")?.parse()?,
        };
        split_config.validate()?;
        let source_records = required_meta(&metadata, "source_records")?.parse()?;
        let selected_records = required_meta(&metadata, "selected_records")?.parse()?;
        let modified_only = required_meta(&metadata, "modified_only")?.parse()?;
        let single_modification_family_only =
            required_meta(&metadata, "single_modification_family_only")?.parse()?;
        let excluded_mixed_family_records =
            required_meta(&metadata, "excluded_mixed_family_records")?.parse()?;
        if entries.len() != selected_records {
            return Err(anyhow!(
                "foundation benchmark contains {} entries but metadata declares {selected_records}",
                entries.len()
            ));
        }
        let summary = SplitSummary {
            total_records: selected_records,
            total_groups: required_meta(&metadata, "total_groups")?.parse()?,
            train_records: required_meta(&metadata, "train_records")?.parse()?,
            validation_records: required_meta(&metadata, "validation_records")?.parse()?,
            test_records: required_meta(&metadata, "test_records")?.parse()?,
            train_groups: required_meta(&metadata, "train_groups")?.parse()?,
            validation_groups: required_meta(&metadata, "validation_groups")?.parse()?,
            test_groups: required_meta(&metadata, "test_groups")?.parse()?,
        };
        if summary.train_records + summary.validation_records + summary.test_records
            != selected_records
        {
            return Err(anyhow!(
                "foundation benchmark partition counts do not sum to selected_records"
            ));
        }
        Ok(Self {
            format_version,
            dataset_fingerprint: u64::from_str_radix(fingerprint, 16)?,
            source_records,
            selected_records,
            modified_only,
            single_modification_family_only,
            excluded_mixed_family_records,
            split_config,
            summary,
            entries,
        })
    }

    /// Validate fingerprints and leakage boundaries against a loaded dataset,
    /// returning the original indices for each partition.
    pub fn validate_against_records(&self, records: &[TrainingRecord]) -> Result<SplitIndices> {
        if self.format_version != BENCHMARK_MANIFEST_VERSION {
            return Err(anyhow!(
                "unsupported foundation benchmark manifest version {}",
                self.format_version
            ));
        }
        if self.source_records != records.len() {
            return Err(anyhow!(
                "foundation benchmark expects {} source records but loader produced {}",
                self.source_records,
                records.len()
            ));
        }
        let mut selected = Vec::<usize>::with_capacity(self.entries.len());
        let mut seen = BTreeSet::<usize>::new();
        for entry in &self.entries {
            if !seen.insert(entry.record_index) {
                return Err(anyhow!(
                    "foundation benchmark repeats record index {}",
                    entry.record_index
                ));
            }
            let record = records.get(entry.record_index).ok_or_else(|| {
                anyhow!(
                    "foundation benchmark record index {} is out of bounds",
                    entry.record_index
                )
            })?;
            let fingerprint = record_fingerprint(record);
            if fingerprint != entry.record_fingerprint {
                return Err(anyhow!(
                    "foundation benchmark record {} fingerprint changed: expected {:016x}, observed {:016x}",
                    entry.record_index,
                    entry.record_fingerprint,
                    fingerprint
                ));
            }
            selected.push(entry.record_index);
        }
        let all_indices: Vec<usize> = (0..records.len()).collect();
        let fingerprint = dataset_fingerprint(records, &all_indices)?;
        if fingerprint != self.dataset_fingerprint {
            return Err(anyhow!(
                "foundation benchmark dataset fingerprint changed: expected {:016x}, observed {:016x}",
                self.dataset_fingerprint,
                fingerprint
            ));
        }
        validate_manifest_leakage(self)?;

        let mut train = Vec::new();
        let mut validation = Vec::new();
        let mut test = Vec::new();
        for entry in &self.entries {
            match entry.partition {
                Partition::Train => train.push(entry.record_index),
                Partition::Validation => validation.push(entry.record_index),
                Partition::Test => test.push(entry.record_index),
            }
        }
        train.sort_unstable();
        validation.sort_unstable();
        test.sort_unstable();
        Ok(SplitIndices {
            train,
            validation,
            test,
            summary: self.summary.clone(),
        })
    }
}

/// Format an `f64` so the written text parses back to the identical value.
///
/// Rust's default `Display` for `f64` already emits the shortest decimal string
/// that round-trips, so fraction metadata written here is read back unchanged by
/// [`BenchmarkManifest::read_tsv`]. The assertion documents and guards
/// that contract (a fixed-precision `{:.12}` could round a just-valid fraction
/// up to an invalid one, e.g. `0.4999999999999` -> `0.500000000000`).
fn round_trip_f64(value: f64) -> String {
    let text = format!("{value}");
    debug_assert_eq!(
        text.parse::<f64>().ok(),
        Some(value),
        "f64 {value} did not round-trip through its Display form"
    );
    text
}

/// Opt-in specification to derive a benchmark manifest from the loaded corpus.
#[derive(Debug, Clone, Deserialize)]
pub struct BenchmarkBuildSpec {
    /// Deterministic split configuration (defaults to the standard sequence split).
    #[serde(default)]
    pub split: SplitConfig,
    /// Restrict the benchmark selection to modified records.
    #[serde(default)]
    pub modified_only: bool,
    /// Optional path to persist the generated manifest for provenance. Defaults to
    /// `benchmark_manifest` when that field is also set.
    #[serde(default)]
    pub write_to: Option<PathBuf>,
}

/// Read a prebuilt benchmark manifest, or build one from the loaded corpus when the
/// run opts in via `build`. Building from the corpus keeps source-record counts and
/// fingerprints consistent by construction, which is what lets small-corpus smoke runs
/// proceed without a full-corpus manifest.
pub fn resolve_benchmark_manifest(
    manifest: Option<&Path>,
    build: Option<&BenchmarkBuildSpec>,
    records: &[TrainingRecord],
) -> Result<BenchmarkManifest> {
    let benchmark = match build {
        Some(spec) => {
            let benchmark = build_foundation_benchmark_manifest(
                records,
                spec.split.clone(),
                spec.modified_only,
            )
            .context("build foundation benchmark manifest from corpus")?;
            if let Some(path) = spec.write_to.as_deref().or(manifest) {
                benchmark
                    .write_tsv(path)
                    .with_context(|| format!("write generated benchmark {}", path.display()))?;
            }
            benchmark
        }
        None => {
            let path = manifest.context(
                "foundation run requires either `benchmark_manifest` or `benchmark_build`",
            )?;
            BenchmarkManifest::read_tsv(path)
                .with_context(|| format!("read benchmark {}", path.display()))?
        }
    };
    // Always holds for built manifests; kept as a guard against build/validate divergence.
    benchmark.validate_against_records(records)?;
    Ok(benchmark)
}

/// Build a reusable benchmark manifest from loaded records.
pub fn build_foundation_benchmark_manifest(
    records: &[TrainingRecord],
    split_config: SplitConfig,
    modified_only: bool,
) -> Result<BenchmarkManifest> {
    if split_config.mode == SplitMode::ModificationFamily && !modified_only {
        return Err(anyhow!(
            "modification-family benchmarks must set modified_only=true so the unmodified corpus does not become one dominant identity group"
        ));
    }
    let single_modification_family_only = split_config.mode == SplitMode::ModificationFamily;
    let mut excluded_mixed_family_records = 0usize;
    let mut selected = Vec::<usize>::new();
    for (index, record) in records.iter().enumerate() {
        if modified_only && record.peptidoform.modifications.is_empty() {
            continue;
        }
        if single_modification_family_only {
            let families = canonical_modification_families(record, index)?;
            if families.len() != 1 {
                excluded_mixed_family_records += 1;
                continue;
            }
        }
        selected.push(index);
    }
    if selected.is_empty() {
        return Err(anyhow!(
            "foundation benchmark selection contains zero records"
        ));
    }
    let split = split_foundation_record_indices(records, &selected, &split_config)?;
    let mut partition = BTreeMap::<usize, Partition>::new();
    for &index in &split.train {
        partition.insert(index, Partition::Train);
    }
    for &index in &split.validation {
        partition.insert(index, Partition::Validation);
    }
    for &index in &split.test {
        partition.insert(index, Partition::Test);
    }

    let mut entries = Vec::with_capacity(selected.len());
    for &index in &selected {
        let record = &records[index];
        entries.push(BenchmarkEntry {
            record_index: index,
            record_fingerprint: record_fingerprint(record),
            partition: partition[&index],
            identity_key: split_group_key(record, split_config.mode, index)?,
            sequence: record.peptidoform.sequence.clone(),
            peptidoform: canonical_peptidoform_label(&record.peptidoform),
        });
    }
    entries.sort_by_key(|entry| entry.record_index);
    let manifest = BenchmarkManifest {
        format_version: BENCHMARK_MANIFEST_VERSION,
        dataset_fingerprint: {
            let all_indices: Vec<usize> = (0..records.len()).collect();
            dataset_fingerprint(records, &all_indices)?
        },
        source_records: records.len(),
        selected_records: selected.len(),
        modified_only,
        single_modification_family_only,
        excluded_mixed_family_records,
        split_config,
        summary: split.summary,
        entries,
    };
    validate_manifest_leakage(&manifest)?;
    Ok(manifest)
}

/// Stable content fingerprint for one foundation training record.
pub fn record_fingerprint(record: &TrainingRecord) -> u64 {
    let mut hash = StableFnv64::new();
    hash.str(&record.peptidoform.sequence);
    let mut modifications = record.peptidoform.modifications.clone();
    modifications.sort_by(|left, right| {
        left.residue_index
            .cmp(&right.residue_index)
            .then_with(|| left.unimod_id.cmp(&right.unimod_id))
            .then_with(|| left.mass_delta.to_bits().cmp(&right.mass_delta.to_bits()))
    });
    hash.usize(modifications.len());
    for modification in modifications {
        hash.usize(modification.residue_index);
        hash.u32(modification.unimod_id.unwrap_or(u32::MAX));
        hash.u32(modification.mass_delta.to_bits());
        hash.str(&format!("{:?}", modification.site));
    }
    hash.option_f32(record.retention_time.normalized);
    // Preserve historical fingerprints for raw/source-native corpora. Harmonized RT is a new
    // optional semantic layer and contributes only when a TRAIN-fit transform was applied.
    if record.retention_time.harmonized.is_some() {
        hash.str("harmonized-rt-v1");
        hash.option_f32(record.retention_time.harmonized);
    }
    hash.option_f32(record.retention_time.observed_seconds);
    hash.option_f32(record.ccs);
    hash.option_i32(record.context.charge);
    hash.option_f32(record.context.precursor_mz);
    hash.option_f32(record.context.nce);
    hash.option_u32(record.context.instrument_id);
    hash.option_str(record.context.instrument_name.as_deref());
    hash.option_f32(record.context.ion_mobility);
    hash.option_f32(record.context.gradient_seconds);
    hash.option_str(record.run_id.as_deref());

    // Keep the historical forward-training fingerprint contract stable when
    // observed/library product m/z is retained for the new inverse lane.
    // Diffusion datasets will receive a separate spectrum-aware fingerprint
    // once their observed-spectrum manifests are materialized.
    let mut fragments: Vec<(usize, usize, u32)> = record
        .fragments
        .iter()
        .map(|fragment| {
            (
                fragment.cleavage_index,
                fragment.channel,
                fragment.intensity.to_bits(),
            )
        })
        .collect();
    fragments.sort_unstable();
    hash.usize(fragments.len());
    for (cleavage, channel, intensity) in fragments {
        hash.usize(cleavage);
        hash.usize(channel);
        hash.u32(intensity);
    }

    // Raw unannotated spectra are a new record field and therefore do not
    // affect historical table-only fingerprints when absent. When present,
    // include them so MSP-backed benchmark manifests cannot silently validate
    // against changed peak content.
    if !record.observed_spectrum_peaks.is_empty() {
        hash.str("raw-observed-spectrum-v1");
        let mut peaks: Vec<(u32, u32)> = record
            .observed_spectrum_peaks
            .iter()
            .map(|peak| (peak.mz.to_bits(), peak.intensity.to_bits()))
            .collect();
        peaks.sort_unstable();
        hash.usize(peaks.len());
        for (mz, intensity) in peaks {
            hash.u32(mz);
            hash.u32(intensity);
        }
    }
    hash.finish()
}

/// Stable order-independent fingerprint over selected records.
pub fn dataset_fingerprint(records: &[TrainingRecord], selected_indices: &[usize]) -> Result<u64> {
    let mut record_hashes = Vec::<u64>::with_capacity(selected_indices.len());
    for &index in selected_indices {
        let record = records.get(index).ok_or_else(|| {
            anyhow!("foundation dataset fingerprint index {index} is out of bounds")
        })?;
        record_hashes.push(record_fingerprint(record));
    }
    record_hashes.sort_unstable();
    let mut hash = StableFnv64::new();
    hash.usize(record_hashes.len());
    for value in record_hashes {
        hash.u64(value);
    }
    Ok(hash.finish())
}

fn canonical_modification_families(
    record: &TrainingRecord,
    record_index: usize,
) -> Result<BTreeSet<u32>> {
    let mut families = BTreeSet::<u32>::new();
    for modification in &record.peptidoform.modifications {
        let Some(unimod_id) = modification.unimod_id else {
            return Err(anyhow!(
                "record {record_index} contains a non-canonical modification; strict PTM-family benchmarks require UniMod identity"
            ));
        };
        families.insert(unimod_id);
    }
    Ok(families)
}

fn validate_manifest_leakage(manifest: &BenchmarkManifest) -> Result<()> {
    match manifest.split_config.mode {
        SplitMode::ModificationFamily => {
            let mut family_partition = BTreeMap::<String, Partition>::new();
            for entry in &manifest.entries {
                for family in entry
                    .identity_key
                    .split('|')
                    .filter(|value| !value.is_empty())
                {
                    if family == "unmodified" {
                        continue;
                    }
                    if let Some(existing) =
                        family_partition.insert(family.to_string(), entry.partition)
                    {
                        if existing != entry.partition {
                            return Err(anyhow!(
                                "PTM family {family} crosses benchmark partitions ({:?} vs {:?})",
                                existing,
                                entry.partition
                            ));
                        }
                    }
                }
            }
        }
        _ => {
            let mut group_partition = BTreeMap::<String, Partition>::new();
            for entry in &manifest.entries {
                if let Some(existing) =
                    group_partition.insert(entry.identity_key.clone(), entry.partition)
                {
                    if existing != entry.partition {
                        return Err(anyhow!(
                            "foundation split identity '{}' crosses benchmark partitions",
                            entry.identity_key
                        ));
                    }
                }
            }
        }
    }
    Ok(())
}

fn split_mode_name(mode: SplitMode) -> &'static str {
    match mode {
        SplitMode::Sequence => "sequence",
        SplitMode::Peptidoform => "peptidoform",
        SplitMode::Run => "run",
        SplitMode::Instrument => "instrument",
        SplitMode::ModificationSignature => "modification-signature",
        SplitMode::ModificationFamily => "modification-family",
    }
}

fn parse_split_mode(value: &str) -> Result<SplitMode> {
    match value {
        "sequence" => Ok(SplitMode::Sequence),
        "peptidoform" => Ok(SplitMode::Peptidoform),
        "run" => Ok(SplitMode::Run),
        "instrument" => Ok(SplitMode::Instrument),
        "modification-signature" => Ok(SplitMode::ModificationSignature),
        "modification-family" => Ok(SplitMode::ModificationFamily),
        other => Err(anyhow!("unknown foundation split mode '{other}'")),
    }
}

fn required_meta<'a>(metadata: &'a BTreeMap<String, String>, key: &str) -> Result<&'a str> {
    metadata
        .get(key)
        .map(String::as_str)
        .ok_or_else(|| anyhow!("foundation benchmark is missing metadata key '{key}'"))
}

fn escape_tsv(value: &str) -> String {
    value
        .replace('\\', "\\\\")
        .replace('\t', "\\t")
        .replace('\n', "\\n")
        .replace('\r', "\\r")
}

fn unescape_tsv(value: &str) -> Result<String> {
    let mut output = String::with_capacity(value.len());
    let mut chars = value.chars();
    while let Some(character) = chars.next() {
        if character != '\\' {
            output.push(character);
            continue;
        }
        let Some(escaped) = chars.next() else {
            return Err(anyhow!("unterminated escape in foundation benchmark field"));
        };
        output.push(match escaped {
            '\\' => '\\',
            't' => '\t',
            'n' => '\n',
            'r' => '\r',
            other => return Err(anyhow!("unsupported foundation benchmark escape \\{other}")),
        });
    }
    Ok(output)
}

struct StableFnv64(u64);

impl StableFnv64 {
    fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }

    fn bytes(&mut self, bytes: &[u8]) {
        for byte in bytes {
            self.0 ^= u64::from(*byte);
            self.0 = self.0.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }

    fn u32(&mut self, value: u32) {
        self.bytes(&value.to_le_bytes());
    }

    fn u64(&mut self, value: u64) {
        self.bytes(&value.to_le_bytes());
    }

    fn usize(&mut self, value: usize) {
        self.u64(value as u64);
    }

    fn str(&mut self, value: &str) {
        self.usize(value.len());
        self.bytes(value.as_bytes());
    }

    fn option_f32(&mut self, value: Option<f32>) {
        match value {
            Some(value) => {
                self.bytes(&[1]);
                self.u32(value.to_bits());
            }
            None => self.bytes(&[0]),
        }
    }

    fn option_i32(&mut self, value: Option<i32>) {
        match value {
            Some(value) => {
                self.bytes(&[1]);
                self.bytes(&value.to_le_bytes());
            }
            None => self.bytes(&[0]),
        }
    }

    fn option_u32(&mut self, value: Option<u32>) {
        match value {
            Some(value) => {
                self.bytes(&[1]);
                self.u32(value);
            }
            None => self.bytes(&[0]),
        }
    }

    fn option_str(&mut self, value: Option<&str>) {
        match value {
            Some(value) => {
                self.bytes(&[1]);
                self.str(value);
            }
            None => self.bytes(&[0]),
        }
    }

    fn finish(self) -> u64 {
        self.0
    }
}

#[cfg(test)]
mod tests {
    use super::{
        build_foundation_benchmark_manifest, round_trip_f64, BenchmarkBuildSpec, BenchmarkManifest,
        SplitConfig,
    };

    #[test]
    fn fractions_round_trip_without_crossing_validity_boundary() {
        // The historical `{:.12}` serialization rounded `0.4999999999999` up to
        // `0.500000000000`, which pushed validation+test to exactly 1.0 and made
        // `read_tsv` reject a manifest that passed in-memory validation. The
        // round-trip formatter must preserve the exact value.
        for v in [
            0.5_f64,
            0.4999999999999,
            0.049734440366,
            0.050606232894,
            0.1,
            0.0,
        ] {
            let text = round_trip_f64(v);
            assert_eq!(text.parse::<f64>().unwrap(), v, "round-trip failed for {v}");
        }
        // The specific regressing pair must stay strictly below 1.0 once written,
        // so the reloaded split config still validates.
        let a: f64 = round_trip_f64(0.5).parse().unwrap();
        let b: f64 = round_trip_f64(0.4999999999999).parse().unwrap();
        assert!(a + b < 1.0, "serialized fractions must remain < 1.0");
    }

    /// Small-corpus smoke gate: a benchmark built from the loaded corpus must round-trip
    /// through write/read and validate against those exact records, with no prebuilt
    /// full-corpus manifest. This is what unblocks QAT / pruning / distillation smokes.
    #[test]
    fn benchmark_built_from_small_corpus_round_trips_and_validates() {
        use super::super::data::{RetentionTimeLabels, TrainingRecord};
        use super::super::featurize::Peptidoform;

        let residues = [
            "A", "C", "D", "E", "F", "G", "H", "I", "K", "L", "M", "N", "P", "Q", "R", "S",
        ];
        let records: Vec<TrainingRecord> = residues
            .iter()
            .enumerate()
            .map(|(i, r)| TrainingRecord {
                peptidoform: Peptidoform::unmodified(format!("{r}EPTIDEK{r}")),
                retention_time: RetentionTimeLabels {
                    normalized: Some(10.0 + i as f32),
                    harmonized: None,
                    observed_seconds: None,
                },
                ccs: None,
                fragments: Vec::new(),
                observed_spectrum_peaks: Vec::new(),
                context: Default::default(),
                run_id: None,
            })
            .collect();

        let split = SplitConfig {
            validation_fraction: 0.2,
            test_fraction: 0.2,
            ..SplitConfig::default()
        };
        let manifest = build_foundation_benchmark_manifest(&records, split, false)
            .expect("build benchmark from small corpus");
        assert_eq!(manifest.source_records, records.len());
        // No modified_only filter, so every record is selected.
        assert_eq!(manifest.selected_records, records.len());

        let path = std::env::temp_dir().join(format!(
            "redeem_smoke_benchmark_{}_{}.tsv",
            std::process::id(),
            records.len()
        ));
        manifest
            .write_tsv(&path)
            .expect("write generated benchmark");
        let reloaded = BenchmarkManifest::read_tsv(&path).expect("read generated benchmark");
        reloaded
            .validate_against_records(&records)
            .expect("generated benchmark validates against its own corpus");
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn benchmark_build_spec_deserializes_defaults_and_overrides() {
        // Empty mapping: every field must default, so a run can opt in with just
        // `benchmark_build: {}` and get the standard sequence split.
        let defaults: BenchmarkBuildSpec =
            serde_yaml::from_str("{}").expect("empty benchmark_build spec deserializes");
        assert!(!defaults.modified_only);
        assert!(defaults.write_to.is_none());

        let populated: BenchmarkBuildSpec = serde_yaml::from_str(
            "modified_only: true\nwrite_to: /tmp/derived_benchmark.tsv\nsplit:\n  validation_fraction: 0.2\n  test_fraction: 0.2\n",
        )
        .expect("populated benchmark_build spec deserializes");
        assert!(populated.modified_only);
        assert_eq!(
            populated.write_to.as_deref(),
            Some(std::path::Path::new("/tmp/derived_benchmark.tsv"))
        );
        assert!((populated.split.validation_fraction - 0.2).abs() < 1e-6);
        assert!((populated.split.test_fraction - 0.2).abs() < 1e-6);
    }

    // Reproduces the prior small-corpus blocker end to end: the real corpus loader
    // materializes records, the benchmark is built from them, and it must validate
    // against those same records (matching source_records count and fingerprints).
}
