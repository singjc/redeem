//! Tabular dataset loading for foundation-model pretraining and fine-tuning.
//!
//! ReDeeM already consumes several transition-list and spectral-library
//! dialects.  This module provides the foundation model with a deliberately
//! small, schema-tolerant loader that groups long-form fragment rows into one
//! [`FoundationTrainingRecord`](crate::foundation::FoundationTrainingRecord)
//! per precursor observation.  Header matching ignores case, spaces,
//! underscores, and hyphens so OpenSWATH-style and generic TSV/CSV exports can
//! share the same adapter.
//!
//! Normalized RT/iRT and observed chromatographic RT are kept as distinct
//! labels.  This is important for cross-run pretraining: normalized RT is an
//! intrinsic/portable target whereas observed RT depends on LC context.

use super::chemistry::{common_unimod_definition, residue_graph, unimod_requires_exact_graph};
use super::data::{FoundationTrainingRecord, FragmentTarget, RetentionTimeLabels, TrainingContext};
use super::featurize::{
    exact_graph_modification_for, FoundationModification, FoundationModificationSite,
    PeptidoformInput,
};
use crate::utils::peptdeep_utils::ion_mobility_to_ccs_bruker;
use anyhow::{anyhow, Context, Result};
use csv::{ReaderBuilder, StringRecord};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::File;
use std::io::BufReader;
use std::path::Path;

/// Fragment-intensity normalization applied independently to each precursor.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum FragmentIntensityNormalization {
    /// Keep input intensities unchanged.
    None,
    /// Divide all fragment intensities by the precursor's maximum intensity.
    #[default]
    Max,
    /// Divide all fragment intensities by the precursor's summed intensity.
    Sum,
}

/// How missing CCS labels should be derived from ion mobility.
///
/// ReDeeM's existing PeptDeep-compatible conversion assumes Bruker/timsTOF
/// inverse reduced mobility (`1/K0`). Explicit CCS columns always take
/// precedence over derived values.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum FoundationCcsDerivationMode {
    /// Preserve legacy behavior and never synthesize CCS labels.
    #[default]
    Disabled,
    /// Fill missing CCS from ion mobility, precursor m/z, and positive charge
    /// using ReDeeM's Bruker/timsTOF `1/K0 -> CCS` conversion.
    AutoBruker,
}

/// Options controlling schema inference and default acquisition context.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct FoundationTableLoaderConfig {
    /// Optional explicit delimiter.  When absent, `.tsv` uses tab and all other
    /// paths use comma.
    pub delimiter: Option<u8>,
    /// Optional NCE supplied at source level when the table has no column.
    /// `None` is fully supported and remains explicitly unknown.
    pub default_nce: Option<f32>,
    /// Optional instrument label supplied at source level. `None` is valid.
    pub default_instrument: Option<String>,
    /// Optional run id assigned to every row when no run column exists.
    /// Run id is provenance/splitting metadata and is not a learned context by default.
    pub default_run_id: Option<String>,
    /// Optional LC gradient duration in seconds supplied at source level.
    /// This is retained for future observed-RT conditioning and may remain unknown.
    pub default_gradient_seconds: Option<f32>,
    /// Optional derivation of missing CCS labels from ion mobility.
    ///
    /// The default is `disabled` for backward compatibility with existing
    /// corpus fingerprints/checkpoints. New Bruker/timsTOF corpora should set
    /// this to `auto-bruker`; it can be disabled globally or per source.
    pub ccs_derivation: FoundationCcsDerivationMode,
    /// Per-precursor fragment-intensity normalization.
    pub fragment_normalization: FragmentIntensityNormalization,
    /// Number of MS2 fragment channels the model will consume. Fragments whose
    /// channel index is `>= fragment_channels` are excluded from the per-record
    /// intensity-normalization denominator, so channels the model does not model
    /// (for example c/z when training a b/y-only 8-channel head) cannot rescale
    /// the retained b/y targets. The collator drops the same channels when it
    /// builds targets, so load-time normalization and collation stay consistent.
    /// Defaults to 8 (historical b/y-only layout); production training overrides
    /// it from `model.peptide.ms2_fragment_channels`.
    pub fragment_channels: usize,
    /// When true, malformed peptide/modification annotations return an error;
    /// otherwise those rows are skipped.
    pub strict: bool,
}

impl Default for FoundationTableLoaderConfig {
    fn default() -> Self {
        Self {
            delimiter: None,
            default_nce: None,
            default_instrument: None,
            default_run_id: None,
            default_gradient_seconds: None,
            ccs_derivation: FoundationCcsDerivationMode::Disabled,
            fragment_normalization: FragmentIntensityNormalization::Max,
            fragment_channels: 8,
            strict: true,
        }
    }
}

/// Stable mapping from instrument names to compact ids used by the context
/// embedding.  Id zero is reserved for unknown/missing instruments.
#[derive(Debug, Clone)]
pub struct InstrumentVocabulary {
    max_size: usize,
    by_name: HashMap<String, u32>,
    names: Vec<String>,
}

impl InstrumentVocabulary {
    /// Create a vocabulary with a fixed maximum number of model categories.
    pub fn new(max_size: usize) -> Self {
        Self {
            max_size: max_size.max(1),
            by_name: HashMap::new(),
            names: vec!["unknown".to_string()],
        }
    }

    /// Return the stable id for `name`, allocating one when capacity permits.
    pub fn id_for(&mut self, name: Option<&str>) -> u32 {
        let Some(name) = name.map(str::trim).filter(|name| !name.is_empty()) else {
            return 0;
        };
        let canonical = name.to_ascii_lowercase();
        if let Some(id) = self.by_name.get(&canonical) {
            return *id;
        }
        if self.names.len() >= self.max_size {
            return 0;
        }
        let id = self.names.len() as u32;
        self.by_name.insert(canonical, id);
        self.names.push(name.to_string());
        id
    }

    /// Instrument labels in id order; element zero is always `unknown`.
    pub fn names(&self) -> &[String] {
        &self.names
    }
}

/// One inferred semantic field in a transition/spectral-library table.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FoundationSchemaField {
    /// Zero-based source-column index.
    pub index: usize,
    /// Original source-column header.
    pub header: String,
}

/// One source column claimed by more than one inferred semantic field.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FoundationSchemaCollision {
    /// Zero-based source-column index.
    pub index: usize,
    /// Original source-column header.
    pub header: String,
    /// Semantic fields that all resolved to this source column.
    pub semantics: Vec<String>,
}

/// Human-readable schema inferred from a transition or spectral-library table.
///
/// The report intentionally preserves original header names so schema decisions
/// made by the permissive alias matcher can be audited before a large training
/// job starts.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FoundationTableSchemaReport {
    /// Adapter/profile selected for this header set.
    ///
    /// Known real-data dialects use explicit source-specific mappings; all
    /// other tables fall back to the generic normalized-header matcher.
    pub profile: String,
    /// All source headers in input order.
    pub headers: Vec<String>,
    /// Peptide or modified-peptide column.
    pub sequence: FoundationSchemaField,
    /// Precursor charge column.
    pub charge: Option<FoundationSchemaField>,
    /// Normalized RT/iRT column.
    pub normalized_rt: Option<FoundationSchemaField>,
    /// Observed chromatographic RT column.
    pub observed_rt: Option<FoundationSchemaField>,
    /// Collision cross section column.
    pub ccs: Option<FoundationSchemaField>,
    /// Precursor m/z column.
    pub precursor_mz: Option<FoundationSchemaField>,
    /// Ion-mobility column.
    pub ion_mobility: Option<FoundationSchemaField>,
    /// NCE/collision-energy column.
    pub nce: Option<FoundationSchemaField>,
    /// Instrument column.
    pub instrument: Option<FoundationSchemaField>,
    /// Run/file identifier column.
    pub run_id: Option<FoundationSchemaField>,
    /// LC-gradient-duration column.
    pub gradient_seconds: Option<FoundationSchemaField>,
    /// Fragment ion-series/type column.
    pub fragment_type: Option<FoundationSchemaField>,
    /// Fragment ordinal/series-number column.
    pub fragment_series: Option<FoundationSchemaField>,
    /// Product/fragment charge column.
    pub fragment_charge: Option<FoundationSchemaField>,
    /// Packed fragment annotation column used by library dialects such as PHL/DPHL.
    pub fragment_annotation: Option<FoundationSchemaField>,
    /// Observed/library product-ion m/z column.
    pub fragment_mz: Option<FoundationSchemaField>,
    /// Fragment intensity column.
    pub fragment_intensity: Option<FoundationSchemaField>,
    /// Fragment neutral-loss column.
    pub fragment_loss: Option<FoundationSchemaField>,
    /// Source columns claimed by multiple semantic fields.  Non-empty output
    /// should be reviewed before using the table for training.
    pub collisions: Vec<FoundationSchemaCollision>,
}

/// Parse/load statistics emitted while inspecting a real training table.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct FoundationTableLoadStats {
    /// Number of physical data rows read after the header.
    pub input_rows: usize,
    /// Number of rows that produced a valid precursor observation.
    pub parsed_rows: usize,
    /// Rows skipped because the peptide field was empty or too short.
    pub skipped_empty_or_short_peptide_rows: usize,
    /// Rows skipped after a parse error in non-strict mode.
    pub skipped_error_rows: usize,
    /// Parsed rows that mapped to a supported MS2 output channel.
    pub supported_fragment_rows: usize,
    /// Supported fragment rows carrying an explicitly observed/library product m/z.
    pub observed_fragment_mz_rows: usize,
    /// Raw unannotated observed-spectrum peaks loaded from entry-oriented
    /// spectral-library formats such as MSP.
    pub raw_observed_peak_rows: usize,
    /// Number of grouped precursor-level records after aggregation.
    pub precursor_records: usize,
    /// Number of unique unmodified peptide sequences.
    pub unique_sequences: usize,
    /// Number of unique peptidoforms including site-specific mass shifts.
    pub unique_peptidoforms: usize,
    /// Grouped records containing at least one modification.
    pub modified_records: usize,
    /// Modified records where every modification has a canonical UniMod id.
    pub canonical_unimod_records: usize,
    /// Modified records containing at least one unresolved/open mass shift.
    pub unresolved_modification_records: usize,
    /// Total modification occurrences across grouped precursor records.
    pub modification_occurrences: usize,
    /// Modification occurrences that can use an explicit local heavy-atom PTM
    /// transformation in the current graph featurizer.
    pub exact_graph_modification_occurrences: usize,
    /// Modification occurrences that still require the pseudo-mass graph
    /// fallback because their chemistry/site is not explicitly implemented.
    pub pseudo_graph_fallback_modification_occurrences: usize,
    /// Exact-graph occurrences grouped by canonical UniMod family.
    pub exact_graph_unimod_occurrences: BTreeMap<String, usize>,
    /// Modification occurrences carrying a canonical UniMod id, keyed by
    /// `UniMod:<id> <name>`.
    pub unimod_occurrences: BTreeMap<String, usize>,
    /// Modification occurrences represented only by a mass delta.
    pub unresolved_mass_shift_occurrences: usize,
    /// N-terminal modification occurrences.
    pub n_terminal_modification_occurrences: usize,
    /// C-terminal modification occurrences.
    pub c_terminal_modification_occurrences: usize,
    /// Records carrying precursor charge.
    pub charge_records: usize,
    /// Records carrying precursor m/z.
    pub precursor_mz_records: usize,
    /// Records carrying ion mobility.
    pub ion_mobility_records: usize,
    /// Records carrying normalized collision energy.
    pub nce_records: usize,
    /// Records carrying an explicit instrument identity.
    pub instrument_records: usize,
    /// Records carrying a non-empty run identifier.
    pub run_id_records: usize,
    /// Records carrying LC gradient duration.
    pub gradient_seconds_records: usize,
    /// Records carrying normalized RT/iRT.
    pub normalized_rt_records: usize,
    /// Minimum finite normalized RT/iRT among grouped records.
    pub min_normalized_rt: Option<f64>,
    /// Mean finite normalized RT/iRT among grouped records.
    pub mean_normalized_rt: Option<f64>,
    /// Maximum finite normalized RT/iRT among grouped records.
    pub max_normalized_rt: Option<f64>,
    /// Records carrying observed chromatographic RT.
    pub observed_rt_records: usize,
    /// Minimum finite observed RT in seconds among grouped records.
    pub min_observed_rt_seconds: Option<f64>,
    /// Mean finite observed RT in seconds among grouped records.
    pub mean_observed_rt_seconds: Option<f64>,
    /// Maximum finite observed RT in seconds among grouped records.
    pub max_observed_rt_seconds: Option<f64>,
    /// Records carrying CCS from either an explicit source column or derivation.
    pub ccs_records: usize,
    /// Records carrying CCS directly from an explicit source column.
    pub explicit_ccs_records: usize,
    /// Records whose missing CCS was derived from ion mobility, precursor m/z,
    /// and charge using the Bruker/timsTOF conversion.
    pub derived_ccs_records: usize,
    /// Minimum finite positive CCS among grouped records.
    pub min_ccs: Option<f64>,
    /// Maximum finite positive CCS among grouped records.
    pub max_ccs: Option<f64>,
    /// Mean finite positive CCS among grouped records.
    pub mean_ccs: Option<f64>,
    /// Records carrying at least one supported fragment target.
    pub ms2_records: usize,
    /// Records carrying at least one supported fragment with observed/library m/z.
    pub observed_spectrum_records: usize,
    /// Distinct non-empty run identifiers.
    pub unique_runs: usize,
    /// Distinct non-empty instrument labels.
    pub unique_instruments: usize,
    /// Minimum peptide length among grouped records.
    pub min_sequence_len: Option<usize>,
    /// Maximum peptide length among grouped records.
    pub max_sequence_len: Option<usize>,
    /// Mean peptide length among grouped records.
    pub mean_sequence_len: Option<f64>,
    /// Up to a small bounded set of parse-error examples collected in
    /// non-strict mode.
    pub error_examples: Vec<String>,
}

/// Auditable result of loading/inspecting one table.
#[derive(Debug, Clone)]
pub struct FoundationTableLoadReport {
    /// Parsed and grouped precursor records.
    pub records: Vec<FoundationTrainingRecord>,
    /// Schema inferred from the original source headers.
    pub schema: FoundationTableSchemaReport,
    /// Input delimiter used by the CSV reader.
    pub delimiter: u8,
    /// Parse and label-coverage statistics.
    pub stats: FoundationTableLoadStats,
}

/// Loaded foundation records plus the instrument vocabulary inferred from the
/// same table(s).
#[derive(Debug, Clone)]
pub struct FoundationDataset {
    /// One grouped training record per precursor observation.
    pub records: Vec<FoundationTrainingRecord>,
    /// Instrument id mapping used by the records.
    pub instruments: InstrumentVocabulary,
}

/// Stateful loader that can accumulate a consistent instrument vocabulary
/// across multiple training tables.
#[derive(Debug, Clone)]
pub struct FoundationDatasetLoader {
    instruments: InstrumentVocabulary,
}

impl FoundationDatasetLoader {
    /// Create a loader using the model's configured instrument vocabulary size.
    pub fn new(instrument_vocab_size: usize) -> Self {
        Self {
            instruments: InstrumentVocabulary::new(instrument_vocab_size),
        }
    }

    /// Load a CSV/TSV transition table and group long fragment rows by
    /// peptidoform, precursor charge, run, NCE, and instrument.
    pub fn load_path<P: AsRef<Path>>(
        &mut self,
        path: P,
        config: &FoundationTableLoaderConfig,
    ) -> Result<Vec<FoundationTrainingRecord>> {
        Ok(self.load_path_with_report(path, config)?.records)
    }

    /// Load a path and retain the inferred schema plus parse/coverage
    /// statistics.  This is intended for validating unfamiliar real-data
    /// exports before using them for pretraining.
    pub fn load_path_with_report<P: AsRef<Path>>(
        &mut self,
        path: P,
        config: &FoundationTableLoaderConfig,
    ) -> Result<FoundationTableLoadReport> {
        let path = path.as_ref();
        let file = File::open(path).with_context(|| format!("failed to open {:?}", path))?;
        let delimiter = infer_delimiter(path, config);
        self.load_reader_with_report(BufReader::new(file), delimiter, config)
            .with_context(|| format!("failed to load foundation table {:?}", path))
    }

    /// Load records from any reader.  This is useful for tests and callers that
    /// already manage decompression/streaming themselves.
    pub fn load_reader<R: std::io::Read>(
        &mut self,
        reader: R,
        delimiter: u8,
        config: &FoundationTableLoaderConfig,
    ) -> Result<Vec<FoundationTrainingRecord>> {
        Ok(self
            .load_reader_with_report(reader, delimiter, config)?
            .records)
    }

    /// Load records and return an auditable schema/coverage report.
    pub fn load_reader_with_report<R: std::io::Read>(
        &mut self,
        reader: R,
        delimiter: u8,
        config: &FoundationTableLoaderConfig,
    ) -> Result<FoundationTableLoadReport> {
        const MAX_ERROR_EXAMPLES: usize = 8;

        let mut csv = ReaderBuilder::new()
            .delimiter(delimiter)
            .has_headers(true)
            .flexible(true)
            .from_reader(reader);
        let headers = csv.headers()?.clone();
        let schema = TableSchema::infer(&headers)?;
        let schema_report = schema.report(&headers);
        if !schema_report.collisions.is_empty() {
            log::warn!(
                "foundation table schema has {} semantic column collision(s); inspect the schema report before training",
                schema_report.collisions.len()
            );
        }
        let mut records = Vec::<FoundationTrainingRecord>::new();
        let mut group_to_index = HashMap::<String, usize>::new();
        let mut explicit_ccs_groups = BTreeSet::<String>::new();
        let mut derived_ccs_groups = BTreeSet::<String>::new();
        let mut stats = FoundationTableLoadStats::default();

        for row_result in csv.records() {
            stats.input_rows += 1;
            let row = match row_result {
                Ok(row) => row,
                Err(error) if !config.strict => {
                    stats.skipped_error_rows += 1;
                    if stats.error_examples.len() < MAX_ERROR_EXAMPLES {
                        stats.error_examples.push(error.to_string());
                    }
                    log::debug!("skipping malformed foundation CSV row: {error}");
                    continue;
                }
                Err(error) => return Err(error.into()),
            };
            let parsed = match self.parse_row(&row, &schema, config) {
                Ok(Some(parsed)) => parsed,
                Ok(None) => {
                    stats.skipped_empty_or_short_peptide_rows += 1;
                    continue;
                }
                Err(error) if !config.strict => {
                    stats.skipped_error_rows += 1;
                    if stats.error_examples.len() < MAX_ERROR_EXAMPLES {
                        stats.error_examples.push(format!("{error:#}"));
                    }
                    log::debug!("skipping foundation row: {error:#}");
                    continue;
                }
                Err(error) => return Err(error),
            };
            stats.parsed_rows += 1;
            if let Some(fragment) = parsed.fragment.as_ref() {
                stats.supported_fragment_rows += 1;
                if fragment.product_mz.is_some() {
                    stats.observed_fragment_mz_rows += 1;
                }
            }

            let ParsedRow {
                group_key,
                peptidoform,
                retention_time,
                ccs,
                ccs_derived,
                fragment,
                context,
                run_id,
            } = parsed;
            let index = if let Some(index) = group_to_index.get(&group_key).copied() {
                index
            } else {
                let index = records.len();
                group_to_index.insert(group_key.clone(), index);
                records.push(FoundationTrainingRecord {
                    peptidoform,
                    retention_time,
                    ccs,
                    fragments: Vec::new(),
                    observed_spectrum_peaks: Vec::new(),
                    context,
                    run_id,
                });
                index
            };
            if ccs.is_some() {
                if ccs_derived {
                    if !explicit_ccs_groups.contains(&group_key) {
                        derived_ccs_groups.insert(group_key.clone());
                        if records[index].ccs.is_none() {
                            records[index].ccs = ccs;
                        }
                    }
                } else {
                    explicit_ccs_groups.insert(group_key.clone());
                    derived_ccs_groups.remove(&group_key);
                    // Explicit source CCS always wins over a value derived from
                    // another row belonging to the same precursor group.
                    records[index].ccs = ccs;
                }
            }
            if let Some(fragment) = fragment {
                records[index].fragments.push(fragment);
            }
        }

        for record in &mut records {
            aggregate_duplicate_fragments(record);
            normalize_fragment_intensities(
                record,
                config.fragment_normalization,
                config.fragment_channels,
            );
        }
        finalize_load_stats(&mut stats, &records);
        stats.explicit_ccs_records = explicit_ccs_groups.len();
        stats.derived_ccs_records = derived_ccs_groups.len();

        Ok(FoundationTableLoadReport {
            records,
            schema: schema_report,
            delimiter,
            stats,
        })
    }

    /// Allocate or retrieve an instrument id for non-tabular source adapters.
    pub(crate) fn instrument_id_for(&mut self, name: Option<&str>) -> u32 {
        self.instruments.id_for(name)
    }

    /// Return the currently accumulated instrument vocabulary.
    pub fn instruments(&self) -> &InstrumentVocabulary {
        &self.instruments
    }

    /// Consume the loader and package records with the inferred vocabulary.
    pub fn finish(self, records: Vec<FoundationTrainingRecord>) -> FoundationDataset {
        FoundationDataset {
            records,
            instruments: self.instruments,
        }
    }

    fn parse_row(
        &mut self,
        row: &StringRecord,
        schema: &TableSchema,
        config: &FoundationTableLoaderConfig,
    ) -> Result<Option<ParsedRow>> {
        let raw_sequence = field(row, Some(schema.sequence)).unwrap_or("").trim();
        if raw_sequence.is_empty() {
            return Ok(None);
        }
        let peptidoform = parse_modified_peptide(raw_sequence)?;
        if peptidoform.sequence.len() < 2 {
            return Ok(None);
        }

        let charge = parse_i32(field(row, schema.charge));
        let nce = parse_f32(field(row, schema.nce)).or(config.default_nce);
        let instrument_name = field(row, schema.instrument)
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .map(ToOwned::to_owned)
            .or_else(|| config.default_instrument.clone());
        let instrument_id = instrument_name
            .as_deref()
            .map(|name| self.instruments.id_for(Some(name)));
        let run_id = field(row, schema.run_id)
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .map(ToOwned::to_owned)
            .or_else(|| config.default_run_id.clone());
        let normalized_rt = parse_f32(field(row, schema.normalized_rt));
        let observed_rt = parse_f32(field(row, schema.observed_rt));
        let explicit_ccs = parse_f32(field(row, schema.ccs));
        let precursor_mz = parse_f32(field(row, schema.precursor_mz));
        let ion_mobility = parse_f32(field(row, schema.ion_mobility));
        let (ccs, ccs_derived) = resolve_ccs(
            explicit_ccs,
            ion_mobility,
            charge,
            precursor_mz,
            config.ccs_derivation,
        );
        let gradient_seconds =
            parse_f32(field(row, schema.gradient_seconds)).or(config.default_gradient_seconds);

        let fragment = parse_fragment(row, schema, peptidoform.sequence.len())?;
        let group_key = format!(
            "{}\u{1f}{}\u{1f}{}\u{1f}{}\u{1f}{}",
            raw_sequence,
            charge.unwrap_or_default(),
            run_id.as_deref().unwrap_or(""),
            nce.map(|value| format!("{value:.4}")).unwrap_or_default(),
            instrument_name.as_deref().unwrap_or("")
        );

        Ok(Some(ParsedRow {
            group_key,
            peptidoform,
            retention_time: RetentionTimeLabels {
                normalized: normalized_rt,
                harmonized: None,
                observed_seconds: observed_rt,
            },
            ccs,
            ccs_derived,
            fragment,
            context: TrainingContext {
                charge,
                precursor_mz,
                nce,
                instrument_id,
                instrument_name,
                ion_mobility,
                gradient_seconds,
            },
            run_id,
        }))
    }
}

fn resolve_ccs(
    explicit_ccs: Option<f32>,
    ion_mobility: Option<f32>,
    charge: Option<i32>,
    precursor_mz: Option<f32>,
    mode: FoundationCcsDerivationMode,
) -> (Option<f32>, bool) {
    // Preserve explicit source labels exactly as historical loader behavior did.
    // Derivation is only a fill-missing operation.
    if let Some(ccs) = explicit_ccs {
        return (Some(ccs), false);
    }
    if mode == FoundationCcsDerivationMode::Disabled {
        return (None, false);
    }
    let (Some(mobility), Some(charge), Some(precursor_mz)) = (ion_mobility, charge, precursor_mz)
    else {
        return (None, false);
    };
    if !mobility.is_finite()
        || mobility <= 0.0
        || charge <= 0
        || !precursor_mz.is_finite()
        || precursor_mz <= 0.0
    {
        return (None, false);
    }
    let ccs = ion_mobility_to_ccs_bruker(f64::from(mobility), charge, f64::from(precursor_mz));
    if ccs.is_finite() && ccs > 0.0 {
        (Some(ccs), true)
    } else {
        (None, false)
    }
}

#[derive(Debug)]
struct ParsedRow {
    group_key: String,
    peptidoform: PeptidoformInput,
    retention_time: RetentionTimeLabels,
    ccs: Option<f32>,
    ccs_derived: bool,
    fragment: Option<FragmentTarget>,
    context: TrainingContext,
    run_id: Option<String>,
}

#[derive(Debug, Clone, Copy)]
struct TableSchema {
    profile: &'static str,
    sequence: usize,
    charge: Option<usize>,
    normalized_rt: Option<usize>,
    observed_rt: Option<usize>,
    ccs: Option<usize>,
    precursor_mz: Option<usize>,
    ion_mobility: Option<usize>,
    nce: Option<usize>,
    instrument: Option<usize>,
    run_id: Option<usize>,
    gradient_seconds: Option<usize>,
    fragment_type: Option<usize>,
    fragment_series: Option<usize>,
    fragment_charge: Option<usize>,
    fragment_annotation: Option<usize>,
    fragment_mz: Option<usize>,
    fragment_intensity: Option<usize>,
    fragment_loss: Option<usize>,
}

impl TableSchema {
    fn infer(headers: &StringRecord) -> Result<Self> {
        if is_ip2_bruker_spectral_library(headers) {
            return Self::ip2_bruker(headers);
        }
        if is_pan_human_transition_library(headers) {
            return Self::pan_human_transition_library(headers);
        }
        if is_openswath_finetuning_table(headers) {
            return Self::openswath_finetuning(headers);
        }
        Self::generic(headers)
    }

    fn openswath_finetuning(headers: &StringRecord) -> Result<Self> {
        Ok(Self {
            profile: "openswath_finetuning",
            sequence: require_header(headers, "sequence")?,
            charge: exact_header(headers, "precursor_charge"),
            normalized_rt: None,
            observed_rt: exact_header(headers, "retention_time"),
            ccs: None,
            precursor_mz: exact_header(headers, "precursor_mz"),
            ion_mobility: exact_header(headers, "ion_mobility"),
            nce: None,
            instrument: None,
            run_id: None,
            gradient_seconds: None,
            fragment_type: exact_header(headers, "fragment_type"),
            fragment_series: exact_header(headers, "fragment_series_number"),
            fragment_charge: exact_header(headers, "product_charge"),
            fragment_annotation: None,
            fragment_mz: None,
            fragment_intensity: exact_header(headers, "intensity"),
            fragment_loss: None,
        })
    }

    fn ip2_bruker(headers: &StringRecord) -> Result<Self> {
        Ok(Self {
            profile: "ip2_bruker_spectral_library",
            // This table contains both naked and modified peptide columns.
            // Foundation chemistry must consume the modified form or PTM
            // supervision silently disappears.
            sequence: require_header(headers, "ModifiedPeptideSequence")?,
            charge: exact_header(headers, "PrecursorCharge"),
            normalized_rt: exact_header(headers, "NormalizedRetentionTime"),
            observed_rt: exact_header(headers, "AverageExperimentalRetentionTime"),
            ccs: None,
            precursor_mz: exact_header(headers, "PrecursorMz"),
            ion_mobility: exact_header(headers, "PrecursorIonMobility"),
            nce: None,
            instrument: None,
            run_id: None,
            gradient_seconds: None,
            fragment_type: exact_header(headers, "FragmentType"),
            fragment_series: exact_header(headers, "FragmentSeriesNumber"),
            fragment_charge: exact_header(headers, "FragmentCharge"),
            fragment_annotation: None,
            fragment_mz: exact_header(headers, "ProductMz"),
            fragment_intensity: exact_header(headers, "LibraryIntensity"),
            fragment_loss: exact_header(headers, "FragmentLossType"),
        })
    }

    fn pan_human_transition_library(headers: &StringRecord) -> Result<Self> {
        Ok(Self {
            profile: "pan_human_transition_library",
            sequence: require_header(headers, "FullUniModPeptideName")?,
            charge: exact_header(headers, "PrecursorCharge"),
            normalized_rt: exact_header(headers, "Tr_recalibrated"),
            observed_rt: None,
            ccs: None,
            precursor_mz: exact_header(headers, "PrecursorMz"),
            ion_mobility: None,
            nce: None,
            instrument: None,
            run_id: None,
            gradient_seconds: None,
            fragment_type: None,
            fragment_series: None,
            fragment_charge: None,
            fragment_annotation: exact_header(headers, "Annotation"),
            fragment_mz: exact_header(headers, "ProductMz"),
            fragment_intensity: exact_header(headers, "LibraryIntensity"),
            fragment_loss: None,
        })
    }

    fn generic(headers: &StringRecord) -> Result<Self> {
        let sequence = find_header(
            headers,
            &[
                "modifiedpeptidesequence",
                "modifiedpeptide",
                "fullpeptidename",
                "modified_sequence",
                "modifiedsequence",
                "sequence",
                "naked_sequence",
                "peptide_sequence",
                "peptide",
            ],
        )
        .ok_or_else(|| anyhow!("no peptide-sequence column found in table headers"))?;
        let normalized_rt = find_header(
            headers,
            &[
                "normalizedretentiontime",
                "normalized_retention_time",
                "irt",
                "indexedretentiontime",
                "normalizedrt",
            ],
        );
        let observed_rt = find_header_excluding(
            headers,
            &[
                "observedretentiontime",
                "observed_retention_time",
                "retention_time",
                "retentiontime",
                "retention time",
                "rtseconds",
                "rt",
            ],
            normalized_rt,
        );
        Ok(Self {
            profile: "generic",
            sequence,
            charge: find_header(headers, &["precursorcharge", "precursor_charge", "charge"]),
            normalized_rt,
            observed_rt,
            ccs: find_header(headers, &["ccs", "collisioncrosssection"]),
            precursor_mz: find_header(
                headers,
                &[
                    "precursormz",
                    "precursor_mz",
                    "precursor mass",
                    "precursor_mass",
                ],
            ),
            ion_mobility: find_header(
                headers,
                &["precursorionmobility", "ion_mobility", "ionmobility", "im"],
            ),
            nce: find_header(
                headers,
                &["collisionenergy", "normalizedcollisionenergy", "nce"],
            ),
            instrument: find_header(headers, &["instrument", "instrumenttype", "massanalyzer"]),
            run_id: find_header(
                headers,
                &["run", "runid", "run_id", "filename", "file", "rawfile"],
            ),
            gradient_seconds: find_header(
                headers,
                &[
                    "gradientseconds",
                    "gradient_seconds",
                    "gradienttime",
                    "gradient_time",
                ],
            ),
            fragment_type: find_header(
                headers,
                &["fragmenttype", "fragment_type", "iontype", "ion_type"],
            ),
            fragment_series: find_header(
                headers,
                &[
                    "fragmentseriesnumber",
                    "fragment_series_number",
                    "seriesnumber",
                    "series_number",
                    "ordinal",
                ],
            ),
            fragment_charge: find_header(
                headers,
                &[
                    "productcharge",
                    "product_charge",
                    "fragmentcharge",
                    "fragment_charge",
                ],
            ),
            fragment_annotation: find_header(
                headers,
                &["annotation", "fragmentannotation", "fragment_annotation"],
            ),
            fragment_mz: find_header(
                headers,
                &["productmz", "product_mz", "fragmentmz", "fragment_mz"],
            ),
            fragment_intensity: find_header(
                headers,
                &[
                    "libraryintensity",
                    "library_intensity",
                    "intensity",
                    "relativeintensity",
                ],
            ),
            fragment_loss: find_header(
                headers,
                &[
                    "fragmentlosstype",
                    "fragment_loss_type",
                    "neutralloss",
                    "neutral_loss",
                    "loss",
                ],
            ),
        })
    }

    fn report(&self, headers: &StringRecord) -> FoundationTableSchemaReport {
        FoundationTableSchemaReport {
            profile: self.profile.to_string(),
            headers: headers.iter().map(ToOwned::to_owned).collect(),
            sequence: FoundationSchemaField {
                index: self.sequence,
                header: headers.get(self.sequence).unwrap_or_default().to_string(),
            },
            charge: schema_field(headers, self.charge),
            normalized_rt: schema_field(headers, self.normalized_rt),
            observed_rt: schema_field(headers, self.observed_rt),
            ccs: schema_field(headers, self.ccs),
            precursor_mz: schema_field(headers, self.precursor_mz),
            ion_mobility: schema_field(headers, self.ion_mobility),
            nce: schema_field(headers, self.nce),
            instrument: schema_field(headers, self.instrument),
            run_id: schema_field(headers, self.run_id),
            gradient_seconds: schema_field(headers, self.gradient_seconds),
            fragment_type: schema_field(headers, self.fragment_type),
            fragment_series: schema_field(headers, self.fragment_series),
            fragment_charge: schema_field(headers, self.fragment_charge),
            fragment_annotation: schema_field(headers, self.fragment_annotation),
            fragment_mz: schema_field(headers, self.fragment_mz),
            fragment_intensity: schema_field(headers, self.fragment_intensity),
            fragment_loss: schema_field(headers, self.fragment_loss),
            collisions: schema_collisions(self, headers),
        }
    }
}

fn normalized_headers(headers: &StringRecord) -> BTreeSet<String> {
    headers.iter().map(normalize_header).collect()
}

fn is_pan_human_transition_library(headers: &StringRecord) -> bool {
    let headers = normalized_headers(headers);
    [
        "precursormz",
        "productmz",
        "trrecalibrated",
        "libraryintensity",
        "annotation",
        "fullunimodpeptidename",
        "precursorcharge",
    ]
    .iter()
    .all(|header| headers.contains(*header))
}

fn is_openswath_finetuning_table(headers: &StringRecord) -> bool {
    let headers = normalized_headers(headers);
    [
        "sequence",
        "precursormz",
        "precursorcharge",
        "fragmenttype",
        "fragmentseriesnumber",
        "productcharge",
        "retentiontime",
        "ionmobility",
        "intensity",
    ]
    .iter()
    .all(|header| headers.contains(*header))
}

fn is_ip2_bruker_spectral_library(headers: &StringRecord) -> bool {
    let headers = normalized_headers(headers);
    [
        "peptidesequence",
        "modifiedpeptidesequence",
        "precursorcharge",
        "libraryintensity",
        "normalizedretentiontime",
        "precursorionmobility",
        "fragmenttype",
        "fragmentcharge",
        "fragmentseriesnumber",
        "fragmentlosstype",
    ]
    .iter()
    .all(|header| headers.contains(*header))
}

fn exact_header(headers: &StringRecord, name: &str) -> Option<usize> {
    let name = normalize_header(name);
    headers
        .iter()
        .position(|header| normalize_header(header) == name)
}

fn require_header(headers: &StringRecord, name: &str) -> Result<usize> {
    exact_header(headers, name)
        .ok_or_else(|| anyhow!("required foundation table column '{name}' was not found"))
}

fn infer_delimiter(path: &Path, config: &FoundationTableLoaderConfig) -> u8 {
    config.delimiter.unwrap_or_else(|| {
        let extension = path
            .extension()
            .and_then(|value| value.to_str())
            .unwrap_or_default()
            .to_ascii_lowercase();
        if extension == "tsv" {
            b'\t'
        } else {
            b','
        }
    })
}

fn schema_field(headers: &StringRecord, index: Option<usize>) -> Option<FoundationSchemaField> {
    index.and_then(|index| {
        headers.get(index).map(|header| FoundationSchemaField {
            index,
            header: header.to_string(),
        })
    })
}

fn schema_collisions(
    schema: &TableSchema,
    headers: &StringRecord,
) -> Vec<FoundationSchemaCollision> {
    let fields = [
        ("sequence", Some(schema.sequence)),
        ("charge", schema.charge),
        ("normalized_rt", schema.normalized_rt),
        ("observed_rt", schema.observed_rt),
        ("ccs", schema.ccs),
        ("precursor_mz", schema.precursor_mz),
        ("ion_mobility", schema.ion_mobility),
        ("nce", schema.nce),
        ("instrument", schema.instrument),
        ("run_id", schema.run_id),
        ("gradient_seconds", schema.gradient_seconds),
        ("fragment_type", schema.fragment_type),
        ("fragment_series", schema.fragment_series),
        ("fragment_charge", schema.fragment_charge),
        ("fragment_annotation", schema.fragment_annotation),
        ("fragment_mz", schema.fragment_mz),
        ("fragment_intensity", schema.fragment_intensity),
        ("fragment_loss", schema.fragment_loss),
    ];
    let mut by_index = BTreeMap::<usize, Vec<String>>::new();
    for (semantic, index) in fields {
        if let Some(index) = index {
            by_index
                .entry(index)
                .or_default()
                .push(semantic.to_string());
        }
    }
    by_index
        .into_iter()
        .filter_map(|(index, semantics)| {
            (semantics.len() > 1).then(|| FoundationSchemaCollision {
                index,
                header: headers.get(index).unwrap_or_default().to_string(),
                semantics,
            })
        })
        .collect()
}

pub(crate) fn finalize_load_stats(
    stats: &mut FoundationTableLoadStats,
    records: &[FoundationTrainingRecord],
) {
    stats.precursor_records = records.len();
    let mut sequences = BTreeSet::<String>::new();
    let mut peptidoforms = BTreeSet::<String>::new();
    let mut runs = BTreeSet::<String>::new();
    let mut instruments = BTreeSet::<String>::new();
    let mut total_sequence_len = 0usize;
    let mut ccs_sum = 0.0f64;
    let mut finite_positive_ccs_count = 0usize;
    let mut normalized_rt_sum = 0.0f64;
    let mut finite_normalized_rt_count = 0usize;
    let mut observed_rt_sum = 0.0f64;
    let mut finite_observed_rt_count = 0usize;

    for record in records {
        let sequence_len = record.peptidoform.sequence.len();
        let residues: Vec<char> = record.peptidoform.sequence.chars().collect();
        total_sequence_len += sequence_len;
        stats.min_sequence_len = Some(
            stats
                .min_sequence_len
                .map_or(sequence_len, |current| current.min(sequence_len)),
        );
        stats.max_sequence_len = Some(
            stats
                .max_sequence_len
                .map_or(sequence_len, |current| current.max(sequence_len)),
        );
        sequences.insert(record.peptidoform.sequence.clone());
        peptidoforms.insert(canonical_peptidoform_label(&record.peptidoform));
        if !record.peptidoform.modifications.is_empty() {
            stats.modified_records += 1;
            let mut all_canonical = true;
            let mut has_unresolved = false;
            for modification in &record.peptidoform.modifications {
                stats.modification_occurrences += 1;
                let residue = residues
                    .get(modification.residue_index)
                    .copied()
                    .unwrap_or('X');
                if exact_graph_modification_for(residue, modification).is_some() {
                    stats.exact_graph_modification_occurrences += 1;
                    if let Some(id) = modification.unimod_id {
                        let label = common_unimod_definition(id)
                            .map(|definition| format!("UniMod:{id} {}", definition.name))
                            .unwrap_or_else(|| format!("UniMod:{id}"));
                        *stats
                            .exact_graph_unimod_occurrences
                            .entry(label)
                            .or_insert(0) += 1;
                    }
                } else {
                    stats.pseudo_graph_fallback_modification_occurrences += 1;
                }
                match modification.unimod_id {
                    Some(id) => {
                        let label = common_unimod_definition(id)
                            .map(|definition| format!("UniMod:{id} {}", definition.name))
                            .unwrap_or_else(|| format!("UniMod:{id}"));
                        *stats.unimod_occurrences.entry(label).or_insert(0) += 1;
                    }
                    None => {
                        all_canonical = false;
                        has_unresolved = true;
                        stats.unresolved_mass_shift_occurrences += 1;
                    }
                }
                match modification.site {
                    FoundationModificationSite::NTerm => {
                        stats.n_terminal_modification_occurrences += 1;
                    }
                    FoundationModificationSite::CTerm => {
                        stats.c_terminal_modification_occurrences += 1;
                    }
                    FoundationModificationSite::Residue(_) => {}
                }
            }
            if all_canonical {
                stats.canonical_unimod_records += 1;
            }
            if has_unresolved {
                stats.unresolved_modification_records += 1;
            }
        }
        if record.context.charge.is_some() {
            stats.charge_records += 1;
        }
        if record.context.precursor_mz.is_some() {
            stats.precursor_mz_records += 1;
        }
        if record.context.ion_mobility.is_some() {
            stats.ion_mobility_records += 1;
        }
        if record.context.nce.is_some() {
            stats.nce_records += 1;
        }
        if record
            .context
            .instrument_name
            .as_deref()
            .map(str::trim)
            .is_some_and(|value| !value.is_empty())
        {
            stats.instrument_records += 1;
        }
        if record
            .run_id
            .as_deref()
            .map(str::trim)
            .is_some_and(|value| !value.is_empty())
        {
            stats.run_id_records += 1;
        }
        if record.context.gradient_seconds.is_some() {
            stats.gradient_seconds_records += 1;
        }
        if let Some(rt) = record.retention_time.normalized {
            stats.normalized_rt_records += 1;
            if rt.is_finite() {
                let rt = f64::from(rt);
                finite_normalized_rt_count += 1;
                normalized_rt_sum += rt;
                stats.min_normalized_rt = Some(
                    stats
                        .min_normalized_rt
                        .map_or(rt, |current| current.min(rt)),
                );
                stats.max_normalized_rt = Some(
                    stats
                        .max_normalized_rt
                        .map_or(rt, |current| current.max(rt)),
                );
            }
        }
        if let Some(rt) = record.retention_time.observed_seconds {
            stats.observed_rt_records += 1;
            if rt.is_finite() {
                let rt = f64::from(rt);
                finite_observed_rt_count += 1;
                observed_rt_sum += rt;
                stats.min_observed_rt_seconds = Some(
                    stats
                        .min_observed_rt_seconds
                        .map_or(rt, |current| current.min(rt)),
                );
                stats.max_observed_rt_seconds = Some(
                    stats
                        .max_observed_rt_seconds
                        .map_or(rt, |current| current.max(rt)),
                );
            }
        }
        if let Some(ccs) = record.ccs {
            stats.ccs_records += 1;
            if ccs.is_finite() && ccs > 0.0 {
                let ccs = f64::from(ccs);
                finite_positive_ccs_count += 1;
                ccs_sum += ccs;
                stats.min_ccs = Some(stats.min_ccs.map_or(ccs, |current| current.min(ccs)));
                stats.max_ccs = Some(stats.max_ccs.map_or(ccs, |current| current.max(ccs)));
            }
        }
        let has_annotated_observed_spectrum = !record.fragments.is_empty()
            && record
                .fragments
                .iter()
                .any(|fragment| fragment.product_mz.is_some());
        if !record.fragments.is_empty() {
            stats.ms2_records += 1;
        }
        if has_annotated_observed_spectrum || !record.observed_spectrum_peaks.is_empty() {
            stats.observed_spectrum_records += 1;
        }
        if let Some(run_id) = record
            .run_id
            .as_deref()
            .map(str::trim)
            .filter(|value| !value.is_empty())
        {
            runs.insert(run_id.to_string());
        }
        if let Some(instrument) = record
            .context
            .instrument_name
            .as_deref()
            .map(str::trim)
            .filter(|value| !value.is_empty())
        {
            instruments.insert(instrument.to_ascii_lowercase());
        }
    }

    stats.unique_sequences = sequences.len();
    stats.unique_peptidoforms = peptidoforms.len();
    stats.unique_runs = runs.len();
    stats.unique_instruments = instruments.len();
    stats.mean_sequence_len =
        (!records.is_empty()).then_some(total_sequence_len as f64 / records.len() as f64);
    stats.mean_ccs =
        (finite_positive_ccs_count > 0).then_some(ccs_sum / finite_positive_ccs_count as f64);
    stats.mean_normalized_rt = (finite_normalized_rt_count > 0)
        .then_some(normalized_rt_sum / finite_normalized_rt_count as f64);
    stats.mean_observed_rt_seconds =
        (finite_observed_rt_count > 0).then_some(observed_rt_sum / finite_observed_rt_count as f64);
}

pub(crate) fn canonical_peptidoform_label(peptidoform: &PeptidoformInput) -> String {
    let mut modifications = peptidoform.modifications.clone();
    modifications.sort_by(|left, right| {
        modification_site_sort_key(left.site)
            .cmp(&modification_site_sort_key(right.site))
            .then_with(|| left.residue_index.cmp(&right.residue_index))
            .then_with(|| left.unimod_id.cmp(&right.unimod_id))
            .then_with(|| {
                left.mass_delta
                    .partial_cmp(&right.mass_delta)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
    });
    let mut label = peptidoform.sequence.clone();
    for modification in modifications {
        label.push('|');
        label.push_str(&modification_site_label(modification.site));
        label.push(':');
        label.push_str(&modification.identity_label());
    }
    label
}

fn modification_site_sort_key(site: FoundationModificationSite) -> (u8, usize) {
    match site {
        FoundationModificationSite::NTerm => (0, 0),
        FoundationModificationSite::Residue(index) => (1, index),
        FoundationModificationSite::CTerm => (2, usize::MAX),
    }
}

fn modification_site_label(site: FoundationModificationSite) -> String {
    match site {
        FoundationModificationSite::NTerm => "N-term".to_string(),
        FoundationModificationSite::Residue(index) => format!("R{index}"),
        FoundationModificationSite::CTerm => "C-term".to_string(),
    }
}

fn normalize_header(value: &str) -> String {
    value
        .chars()
        .filter(|ch| !ch.is_whitespace() && *ch != '_' && *ch != '-')
        .flat_map(|ch| ch.to_lowercase())
        .collect()
}

fn find_header(headers: &StringRecord, aliases: &[&str]) -> Option<usize> {
    let aliases: Vec<String> = aliases
        .iter()
        .map(|alias| normalize_header(alias))
        .collect();
    for alias in &aliases {
        if let Some(index) = headers
            .iter()
            .position(|header| normalize_header(header) == *alias)
        {
            return Some(index);
        }
    }

    // Fuzzy substring matching is intentionally disabled for very short aliases
    // such as "nce", "rt", and "im".  For example, "sequence" ends in "nce",
    // which previously caused the peptide column to be misidentified as NCE.
    for alias in aliases.iter().filter(|alias| alias.len() >= 5) {
        if let Some(index) = headers.iter().position(|header| {
            let header = normalize_header(header);
            header.starts_with(alias) || header.ends_with(alias)
        }) {
            return Some(index);
        }
    }
    None
}

fn find_header_excluding(
    headers: &StringRecord,
    aliases: &[&str],
    excluded_index: Option<usize>,
) -> Option<usize> {
    let aliases: Vec<String> = aliases
        .iter()
        .map(|alias| normalize_header(alias))
        .collect();
    for alias in &aliases {
        if let Some(index) = headers.iter().enumerate().find_map(|(index, header)| {
            (Some(index) != excluded_index && normalize_header(header) == *alias).then_some(index)
        }) {
            return Some(index);
        }
    }
    for alias in aliases.iter().filter(|alias| alias.len() >= 5) {
        if let Some(index) = headers.iter().enumerate().find_map(|(index, header)| {
            if Some(index) == excluded_index {
                return None;
            }
            let header = normalize_header(header);
            (header.starts_with(alias) || header.ends_with(alias)).then_some(index)
        }) {
            return Some(index);
        }
    }
    None
}

fn field<'a>(row: &'a StringRecord, index: Option<usize>) -> Option<&'a str> {
    index.and_then(|index| row.get(index))
}

fn parse_f32(value: Option<&str>) -> Option<f32> {
    value
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .and_then(|value| value.parse::<f32>().ok())
        .filter(|value| value.is_finite())
}

fn parse_i32(value: Option<&str>) -> Option<i32> {
    value
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .and_then(|value| value.parse::<i32>().ok())
}

fn parse_fragment(
    row: &StringRecord,
    schema: &TableSchema,
    peptide_len: usize,
) -> Result<Option<FragmentTarget>> {
    if schema.fragment_type.is_none() || schema.fragment_series.is_none() {
        if let (Some(annotation_index), Some(intensity_index)) =
            (schema.fragment_annotation, schema.fragment_intensity)
        {
            return parse_packed_fragment_annotation(
                row,
                annotation_index,
                intensity_index,
                schema.fragment_mz,
                peptide_len,
            );
        }
    }
    let (Some(type_index), Some(series_index), Some(intensity_index)) = (
        schema.fragment_type,
        schema.fragment_series,
        schema.fragment_intensity,
    ) else {
        return Ok(None);
    };
    let fragment_type = row
        .get(type_index)
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    let ordinal = row
        .get(series_index)
        .and_then(|value| value.trim().parse::<usize>().ok())
        .unwrap_or(0);
    let intensity = row
        .get(intensity_index)
        .and_then(|value| value.trim().parse::<f32>().ok())
        .unwrap_or(0.0);
    if ordinal == 0 || !intensity.is_finite() || intensity < 0.0 {
        return Ok(None);
    }
    let charge = field(row, schema.fragment_charge)
        .and_then(|value| value.trim().parse::<usize>().ok())
        .unwrap_or(1);
    let loss = field(row, schema.fragment_loss)
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    let channel = fragment_channel(&fragment_type, charge, &loss)?;
    let Some(channel) = channel else {
        return Ok(None);
    };
    // c ions share b's N-terminal cleavage geometry; z ions (incl. z-radical
    // `z.`) share y's C-terminal geometry.
    let cleavage_index = match fragment_type
        .as_str()
        .trim_end_matches(|c: char| !c.is_ascii_alphabetic())
    {
        "b" | "c" => ordinal.checked_sub(1),
        "y" | "z" => peptide_len.checked_sub(ordinal + 1),
        _ => None,
    };
    let Some(cleavage_index) =
        cleavage_index.filter(|index| *index < peptide_len.saturating_sub(1))
    else {
        return Ok(None);
    };
    let product_mz = parse_f32(field(row, schema.fragment_mz)).filter(|value| *value > 0.0);
    Ok(Some(FragmentTarget {
        cleavage_index,
        channel,
        intensity,
        product_mz,
    }))
}

fn parse_packed_fragment_annotation(
    row: &StringRecord,
    annotation_index: usize,
    intensity_index: usize,
    fragment_mz_index: Option<usize>,
    peptide_len: usize,
) -> Result<Option<FragmentTarget>> {
    let intensity = row
        .get(intensity_index)
        .and_then(|value| value.trim().parse::<f32>().ok())
        .unwrap_or(0.0);
    if !intensity.is_finite() || intensity < 0.0 {
        return Ok(None);
    }
    let product_mz = parse_f32(field(row, fragment_mz_index)).filter(|value| *value > 0.0);
    let annotation = row.get(annotation_index).unwrap_or("").trim();

    for candidate in annotation.split(',') {
        let ion = candidate.split('/').next().unwrap_or("").trim();
        if ion.len() < 2 {
            continue;
        }
        let mut chars = ion.chars();
        let ion_type = chars.next().unwrap().to_ascii_lowercase();
        if ion_type != 'b' && ion_type != 'y' {
            continue;
        }
        let rest: String = chars.collect();
        if rest.contains('-') || rest.contains('+') || rest.contains(':') {
            continue;
        }
        let (ordinal_text, charge_text) = rest
            .split_once('^')
            .map_or((rest.as_str(), None), |(ordinal, charge)| {
                (ordinal, Some(charge))
            });
        let Some(ordinal) = ordinal_text
            .parse::<usize>()
            .ok()
            .filter(|value| *value > 0)
        else {
            continue;
        };
        let charge = charge_text
            .and_then(|value| value.parse::<usize>().ok())
            .unwrap_or(1);
        let fragment_type = ion_type.to_string();
        let Some(channel) = fragment_channel(&fragment_type, charge, "")? else {
            continue;
        };
        let cleavage_index = match ion_type {
            'b' => ordinal.checked_sub(1),
            'y' => peptide_len.checked_sub(ordinal + 1),
            _ => None,
        };
        let Some(cleavage_index) =
            cleavage_index.filter(|index| *index < peptide_len.saturating_sub(1))
        else {
            continue;
        };
        return Ok(Some(FragmentTarget {
            cleavage_index,
            channel,
            intensity,
            product_mz,
        }));
    }
    Ok(None)
}

/// Map an (ion type, fragment charge, neutral loss) triple to the MS2 output
/// channel index, or `None` when the fragment is not modeled.
///
/// Channel layout:
/// * `0..=3` primary b/y (`b+`, `b2+`, `y+`, `y2+`),
/// * `4..=7` b/y neutral losses (`b-H2O`, `y-H2O`, `b-NH3`, `y-NH3`),
/// * `8..=11` ETD/EThcD c/z family (`c+`, `c2+`, `z+`, `z2+`).
///
/// The c/z indices are appended after the historical b/y layout so that the
/// 0..=7 semantics are unchanged. Both the loader (normalization) and the target
/// builder model only channels `< ms2_fragment_channels`, so activation is
/// incremental rather than all-or-nothing: the default of 8 leaves 8..=11 inert
/// (backward-compatible with b/y-only checkpoints), and raising the count turns
/// on c/z one channel at a time (9 adds `c+`, 10 adds `c2+`, 11 adds `z+`, 12
/// adds `z2+` for the full ETD/EThcD family). `FoundationConfig::validate`
/// accepts the intermediate counts 9..=11 for partial c/z supervision.
fn fragment_channel(fragment_type: &str, charge: usize, loss: &str) -> Result<Option<usize>> {
    // ETD z-radical is annotated `z.` / `z\u{2022}`; it shares the z channel family.
    // Strip any trailing non-alphabetic decoration so `z.` normalizes to `z`.
    let fragment_type = fragment_type.trim_end_matches(|c: char| !c.is_ascii_alphabetic());
    let loss = loss.replace(' ', "").replace('_', "").replace('-', "");
    let no_loss = loss.is_empty() || loss == "noloss" || loss == "none";
    if no_loss {
        return Ok(match (fragment_type, charge) {
            ("b", 1) => Some(0),
            ("b", 2) => Some(1),
            ("y", 1) => Some(2),
            ("y", 2) => Some(3),
            ("c", 1) => Some(8),
            ("c", 2) => Some(9),
            ("z", 1) => Some(10),
            ("z", 2) => Some(11),
            _ => None,
        });
    }
    // Neutral-loss channels remain b/y-only; c/z neutral losses are not modeled
    // and are dropped (None) rather than erroring, so an ETD list that happens to
    // carry a c/z loss annotation still loads.
    let is_water = loss.contains("h2o") || loss.contains("water");
    let is_ammonia = loss.contains("nh3") || loss.contains("ammonia");
    Ok(match (fragment_type, is_water, is_ammonia) {
        ("b", true, false) => Some(4),
        ("y", true, false) => Some(5),
        ("b", false, true) => Some(6),
        ("y", false, true) => Some(7),
        ("b" | "y", true, true) => {
            return Err(anyhow!("ambiguous fragment neutral loss '{loss}'"))
        }
        _ => None,
    })
}

fn aggregate_duplicate_fragments(record: &mut FoundationTrainingRecord) {
    let mut merged = HashMap::<(usize, usize), (f32, f64, f64)>::new();
    for fragment in record.fragments.drain(..) {
        let entry = merged
            .entry((fragment.cleavage_index, fragment.channel))
            .or_insert((0.0, 0.0, 0.0));
        entry.0 += fragment.intensity;
        if let Some(mz) = fragment.product_mz.filter(|mz| mz.is_finite() && *mz > 0.0) {
            let weight = f64::from(fragment.intensity.max(f32::EPSILON));
            entry.1 += f64::from(mz) * weight;
            entry.2 += weight;
        }
    }
    let mut fragments: Vec<_> = merged
        .into_iter()
        .map(
            |((cleavage_index, channel), (intensity, weighted_mz, mz_weight))| FragmentTarget {
                cleavage_index,
                channel,
                intensity,
                product_mz: (mz_weight > 0.0).then_some((weighted_mz / mz_weight) as f32),
            },
        )
        .collect();
    fragments.sort_by_key(|fragment| (fragment.cleavage_index, fragment.channel));
    record.fragments = fragments;
}

/// Normalize per-precursor fragment intensities.
///
/// Only fragments the model will consume (`channel < channels`) contribute to
/// the Max/Sum denominator, so channels the current config does not model (for
/// example c/z when `channels == 8`) cannot rescale the retained b/y targets.
/// Every fragment is still divided by that denominator; unmodeled fragments are
/// dropped later by the collator, which applies the same `channel < channels`
/// cutoff.
fn normalize_fragment_intensities(
    record: &mut FoundationTrainingRecord,
    normalization: FragmentIntensityNormalization,
    channels: usize,
) {
    let denominator = match normalization {
        FragmentIntensityNormalization::None => return,
        FragmentIntensityNormalization::Max => record
            .fragments
            .iter()
            .filter(|fragment| fragment.channel < channels)
            .map(|fragment| fragment.intensity)
            .fold(0.0f32, f32::max),
        FragmentIntensityNormalization::Sum => record
            .fragments
            .iter()
            .filter(|fragment| fragment.channel < channels)
            .map(|fragment| fragment.intensity)
            .sum::<f32>(),
    };
    if denominator > 0.0 {
        for fragment in &mut record.fragments {
            fragment.intensity /= denominator;
        }
    }
}

/// Parse a peptide carrying numeric mass-shift annotations into the foundation
/// peptidoform representation.
///
/// Supported forms include `M[+15.9949]`, `C(+57.0215)`, and common
/// `UniMod:<id>` annotations.  Flanking-residue notation such as
/// `K.PEPTIDE.R` is also accepted.  Unknown named modifications return an
/// explicit error rather than silently becoming zero-mass modifications.
pub fn parse_modified_peptide(raw: &str) -> Result<PeptidoformInput> {
    let raw = strip_flanking_residues(raw.trim());
    // Some OpenSWATH exports use a terminal sentinel dot before an N-terminal
    // modification, e.g. `.(UniMod:1)PEPTIDE`.  It is not a residue/flanking
    // amino acid and should not make an otherwise valid peptidoform fail.
    let raw = raw.trim_matches('.');
    let chars: Vec<char> = raw.chars().collect();
    let mut sequence = String::new();
    let mut modifications = Vec::new();
    let mut index = 0usize;
    let mut last_residue = None::<usize>;

    while index < chars.len() {
        let ch = chars[index];
        if ch.is_ascii_alphabetic() {
            let residue = ch.to_ascii_uppercase();
            if !"ACDEFGHIKLMNPQRSTVWY".contains(residue) {
                return Err(anyhow!("unsupported residue '{ch}' in '{raw}'"));
            }
            sequence.push(residue);
            last_residue = Some(sequence.len() - 1);
            index += 1;
            continue;
        }
        if ch == '[' || ch == '(' {
            let closing = if ch == '[' { ']' } else { ')' };
            let start = index + 1;
            let mut end = start;
            while end < chars.len() && chars[end] != closing {
                end += 1;
            }
            if end >= chars.len() {
                return Err(anyhow!("unterminated modification in '{raw}'"));
            }
            let token: String = chars[start..end].iter().collect();
            let parsed = parse_modification_annotation(&token)?;
            let (site, residue_index) = match last_residue {
                Some(residue_index) => (
                    FoundationModificationSite::Residue(residue_index),
                    residue_index,
                ),
                None => (FoundationModificationSite::NTerm, 0),
            };
            let modification = match parsed.unimod_id {
                Some(unimod_id) => FoundationModification::unimod(
                    site,
                    residue_index,
                    unimod_id,
                    parsed.mass_delta,
                ),
                None => FoundationModification::mass_delta_at_site(
                    site,
                    residue_index,
                    parsed.mass_delta,
                ),
            };
            modifications.push(modification);
            index = end + 1;
            continue;
        }
        if ch == '_' || ch == '-' || ch.is_whitespace() {
            index += 1;
            continue;
        }
        return Err(anyhow!("unexpected character '{ch}' in peptide '{raw}'"));
    }

    if sequence.is_empty() {
        return Err(anyhow!("peptide '{raw}' contains no amino acids"));
    }
    let peptide = PeptidoformInput {
        sequence,
        modifications: canonicalize_exact_only_sites(modifications),
    };
    validate_exact_only_chemistry(&peptide).with_context(|| format!("peptide '{raw}'"))?;
    Ok(peptide)
}

/// Gln->pyro-Glu (UniMod:28, position "Any N-term") is canonically an N-terminal
/// modification; `Q[UniMod:28]...` and `[UniMod:28]-Q...` load identically.
fn canonicalize_exact_only_sites(
    mut modifications: Vec<FoundationModification>,
) -> Vec<FoundationModification> {
    for modification in &mut modifications {
        if modification.unimod_id == Some(28)
            && modification.site == FoundationModificationSite::Residue(0)
        {
            modification.site = FoundationModificationSite::NTerm;
        }
    }
    modifications
}

/// Reject, at load time, exact-only accessions on unsupported or ambiguous
/// sites (e.g. methyl-/dimethyl-arginine) and conflicting combinations, using
/// the same chemistry the featurizer applies. Peptides carrying only legacy or
/// open mass-shift modifications are not inspected.
fn validate_exact_only_chemistry(peptide: &PeptidoformInput) -> Result<()> {
    let exact_only =
        |m: &FoundationModification| m.unimod_id.is_some_and(unimod_requires_exact_graph);
    if !peptide.modifications.iter().any(exact_only) {
        return Ok(());
    }
    for (index, residue) in peptide.sequence.chars().enumerate() {
        let requests: Vec<_> = peptide
            .modifications
            .iter()
            .filter(|m| m.residue_index == index)
            .map(FoundationModification::residue_request)
            .collect();
        if !requests
            .iter()
            .any(|r| r.unimod_id.is_some_and(unimod_requires_exact_graph))
        {
            continue;
        }
        let mut graph =
            residue_graph(residue).ok_or_else(|| anyhow!("unsupported residue '{residue}'"))?;
        graph
            .apply_modifications(&requests)
            .map_err(|error| anyhow!(error))?;
    }
    Ok(())
}

fn strip_flanking_residues(raw: &str) -> &str {
    let mut dots = raw.match_indices('.');
    let first = dots.next().map(|(index, _)| index);
    let second = dots.next().map(|(index, _)| index);
    if let (Some(first), Some(second)) = (first, second) {
        if first <= 2 && second > first + 1 && second + 1 < raw.len() {
            return &raw[first + 1..second];
        }
    }
    raw
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct ParsedModificationAnnotation {
    mass_delta: f32,
    unimod_id: Option<u32>,
}

fn parse_modification_annotation(token: &str) -> Result<ParsedModificationAnnotation> {
    let normalized = token.trim().trim_start_matches('+').replace(' ', "");
    if let Ok(value) = normalized.parse::<f32>() {
        return Ok(ParsedModificationAnnotation {
            mass_delta: value,
            unimod_id: None,
        });
    }
    let lowercase = normalized.to_ascii_lowercase();
    if let Some(id) = lowercase
        .strip_prefix("unimod:")
        .and_then(|value| value.parse::<u32>().ok())
    {
        let definition = common_unimod_definition(id).ok_or_else(|| {
            anyhow!("UniMod:{id} is not in the built-in foundation modification registry")
        })?;
        return Ok(ParsedModificationAnnotation {
            mass_delta: definition.mass_delta,
            unimod_id: Some(id),
        });
    }
    Err(anyhow!(
        "unsupported modification annotation '{token}'; provide a numeric mass delta or supported UniMod id"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fragment_channel_maps_by_and_cz_families() {
        // Historical b/y layout is unchanged (0..=7).
        assert_eq!(fragment_channel("b", 1, "").unwrap(), Some(0));
        assert_eq!(fragment_channel("b", 2, "").unwrap(), Some(1));
        assert_eq!(fragment_channel("y", 1, "").unwrap(), Some(2));
        assert_eq!(fragment_channel("y", 2, "").unwrap(), Some(3));
        // Neutral-loss strings arrive already lower-cased from the caller.
        assert_eq!(fragment_channel("b", 1, "h2o").unwrap(), Some(4));
        assert_eq!(fragment_channel("y", 1, "nh3").unwrap(), Some(7));
        // ETD/EThcD c/z family appended at 8..=11.
        assert_eq!(fragment_channel("c", 1, "").unwrap(), Some(8));
        assert_eq!(fragment_channel("c", 2, "").unwrap(), Some(9));
        assert_eq!(fragment_channel("z", 1, "").unwrap(), Some(10));
        assert_eq!(fragment_channel("z", 2, "").unwrap(), Some(11));
        // z-radical annotations (`z.`, `z\u{2022}`) normalize onto the z family.
        assert_eq!(fragment_channel("z.", 1, "").unwrap(), Some(10));
        assert_eq!(fragment_channel("z\u{2022}", 2, "").unwrap(), Some(11));
        // c/z neutral losses are dropped (not modeled); unsupported ion types too.
        assert_eq!(fragment_channel("c", 1, "h2o").unwrap(), None);
        assert_eq!(fragment_channel("a", 1, "").unwrap(), None);
        // A genuinely ambiguous b/y water+ammonia annotation still errors.
        assert!(fragment_channel("b", 1, "h2o+nh3").is_err());
    }

    #[test]
    fn cz_fragments_only_survive_when_config_has_cz_channels() {
        // An ETD transition list with c/z ion types. z-radical uses the `z.` label
        // and the proforma/UniMod bracket notation of the team/Goal-2 converters.
        let table = "ModifiedPeptideSequence\tPrecursorCharge\tNormalizedRetentionTime\tProductMz\tLibraryIntensity\tFragmentType\tFragmentSeriesNumber\tFragmentCharge\tFragmentLossType\n\
PEPTIDEK\t2\t31.5\t229.1\t0.5\tc\t2\t1\t\n\
PEPTIDEK\t2\t31.5\t702.3\t1.0\tz.\t6\t1\t\n\
PEPTIDEK\t2\t31.5\t226.1\t0.4\ty\t2\t1\t\n";
        let config = FoundationTableLoaderConfig {
            strict: false,
            ..FoundationTableLoaderConfig::default()
        };
        let records = FoundationDatasetLoader::new(16)
            .load_reader(table.as_bytes(), b'\t', &config)
            .unwrap();
        assert_eq!(records.len(), 1, "one grouped precursor");
        // The loader assigns c->8, z->10, y->2; the channel count is applied later
        // at target build time, so all three survive parsing.
        let channels: std::collections::BTreeSet<usize> =
            records[0].fragments.iter().map(|f| f.channel).collect();
        assert!(channels.contains(&8), "c+ -> channel 8");
        assert!(channels.contains(&10), "z. (z-radical) -> channel 10");
        assert!(channels.contains(&2), "y+ -> channel 2");
    }

    #[test]
    fn disabled_cz_channels_do_not_rescale_by_targets() {
        // y+ intensity 40 and c+ intensity 100 in the same precursor. With Max
        // normalization and an 8-channel (b/y-only) head, the c+ fragment must not
        // enter the denominator, so the y+ target stays 1.0 (its own max), exactly
        // as before c/z channels existed. With a 12-channel head the c+ fragment is
        // modeled and participates, so y+ normalizes to 40/100 = 0.4.
        let table = "ModifiedPeptideSequence\tPrecursorCharge\tNormalizedRetentionTime\tProductMz\tLibraryIntensity\tFragmentType\tFragmentSeriesNumber\tFragmentCharge\tFragmentLossType\n\
PEPTIDEK\t2\t31.5\t226.1\t40\ty\t2\t1\t\n\
PEPTIDEK\t2\t31.5\t229.1\t100\tc\t2\t1\t\n";
        let y_channel = 2usize;
        let c_channel = 8usize;

        let by_only = FoundationTableLoaderConfig {
            strict: false,
            fragment_channels: 8,
            ..FoundationTableLoaderConfig::default()
        };
        let records = FoundationDatasetLoader::new(16)
            .load_reader(table.as_bytes(), b'\t', &by_only)
            .unwrap();
        let y = records[0]
            .fragments
            .iter()
            .find(|f| f.channel == y_channel)
            .expect("y+ fragment present");
        assert!(
            (y.intensity - 1.0).abs() < 1e-6,
            "b/y normalization must ignore the unmodeled c+ fragment, got {}",
            y.intensity
        );

        let with_cz = FoundationTableLoaderConfig {
            strict: false,
            fragment_channels: 12,
            ..FoundationTableLoaderConfig::default()
        };
        let records = FoundationDatasetLoader::new(16)
            .load_reader(table.as_bytes(), b'\t', &with_cz)
            .unwrap();
        let y = records[0]
            .fragments
            .iter()
            .find(|f| f.channel == y_channel)
            .expect("y+ fragment present");
        let c = records[0]
            .fragments
            .iter()
            .find(|f| f.channel == c_channel)
            .expect("c+ fragment present");
        assert!(
            (y.intensity - 0.4).abs() < 1e-6,
            "with c/z modeled the shared max applies, got {}",
            y.intensity
        );
        assert!(
            (c.intensity - 1.0).abs() < 1e-6,
            "c+ is the max and normalizes to 1.0, got {}",
            c.intensity
        );
    }

    #[test]
    fn parses_numeric_and_unimod_modifications() {
        let peptide = parse_modified_peptide("SKEEET[+79.9663]SIDM(UniMod:35)K").unwrap();
        assert_eq!(peptide.sequence, "SKEEETSIDMK");
        assert_eq!(peptide.modifications.len(), 2);
        assert_eq!(peptide.modifications[0].residue_index, 5);
        assert_eq!(peptide.modifications[0].unimod_id, None);
        assert_eq!(
            peptide.modifications[0].site,
            FoundationModificationSite::Residue(5)
        );
        assert!((peptide.modifications[0].mass_delta - 79.9663).abs() < 1e-4);
        assert_eq!(peptide.modifications[1].unimod_id, Some(35));
        assert_eq!(
            peptide.modifications[1].site,
            FoundationModificationSite::Residue(9)
        );
        assert!((peptide.modifications[1].mass_delta - 15.994915).abs() < 1e-5);
    }

    #[test]
    fn parses_openswath_terminal_sentinel_modification() {
        let peptide = parse_modified_peptide(".(UniMod:1)AAAAAAGAASGLPGPVAQGLK").unwrap();
        assert_eq!(peptide.sequence, "AAAAAAGAASGLPGPVAQGLK");
        assert_eq!(peptide.modifications.len(), 1);
        assert_eq!(peptide.modifications[0].residue_index, 0);
        assert_eq!(peptide.modifications[0].unimod_id, Some(1));
        assert_eq!(
            peptide.modifications[0].site,
            FoundationModificationSite::NTerm
        );
        assert!((peptide.modifications[0].mass_delta - 42.010565).abs() < 1e-5);
    }

    fn corpus_table(rows: &[&str]) -> String {
        let mut table = String::from("ModifiedPeptide\tPrecursorCharge\tNormalizedRetentionTime\n");
        for row in rows {
            table.push_str(row);
            table.push_str("\t2\t31.5\n");
        }
        table
    }

    /// Pseudo-mass nodes are the only atoms with atomic-number feature 0.
    fn pseudo_atom_count(batch: &crate::foundation::FoundationTensorBatch) -> usize {
        let features = batch.atom_feature_dim;
        batch
            .atom_mask
            .iter()
            .enumerate()
            .filter(|(slot, mask)| **mask > 0.0 && batch.atom_features[slot * features] == 0.0)
            .count()
    }

    #[test]
    fn parses_exact_corpus_unimod_annotations_in_corpus_notation() {
        let cases = [
            (
                "AAVVK[UNIMOD:121]FHPIQGHR",
                121,
                FoundationModificationSite::Residue(4),
            ),
            (
                "AAAGAGSAALK[UNIMOD:34]",
                34,
                FoundationModificationSite::Residue(10),
            ),
            (
                "AAGE[UNIMOD:34]QVSNM",
                34,
                FoundationModificationSite::Residue(3),
            ),
            (
                "AEVSDVGNAILDGAK[UNIMOD:36]",
                36,
                FoundationModificationSite::Residue(14),
            ),
            (
                "AEVK[UNIMOD:37]QR",
                37,
                FoundationModificationSite::Residue(3),
            ),
            (
                "AAAAAAALQAK[UNIMOD:259]",
                259,
                FoundationModificationSite::Residue(10),
            ),
            (
                "AAAAAAAAGAFAGR[UNIMOD:267]",
                267,
                FoundationModificationSite::Residue(13),
            ),
            (
                "PEPTIDEK[UNIMOD:188]",
                188,
                FoundationModificationSite::Residue(7),
            ),
            (
                "[UNIMOD:28]QPEPTIDEK",
                28,
                FoundationModificationSite::NTerm,
            ),
            (
                "[UNIMOD:28]-QPEPTIDEK",
                28,
                FoundationModificationSite::NTerm,
            ),
            (
                "Q[UNIMOD:28]PEPTIDEK",
                28,
                FoundationModificationSite::NTerm,
            ),
            (
                ".(UniMod:28)QPEPTIDEK",
                28,
                FoundationModificationSite::NTerm,
            ),
        ];
        for (raw, id, site) in cases {
            let peptide = parse_modified_peptide(raw).unwrap_or_else(|e| panic!("{raw}: {e:#}"));
            assert_eq!(peptide.modifications.len(), 1, "{raw}");
            let modification = &peptide.modifications[0];
            assert_eq!(modification.unimod_id, Some(id), "{raw}");
            assert_eq!(modification.site, site, "{raw}");
            assert_eq!(
                modification.mass_delta,
                common_unimod_definition(id).unwrap().mass_delta,
                "{raw}"
            );
            let residue = peptide
                .sequence
                .chars()
                .nth(modification.residue_index)
                .unwrap();
            assert!(
                exact_graph_modification_for(residue, modification).is_some(),
                "{raw}"
            );
        }
        // Stacked label + structural PTM on one lysine is preserved in order.
        let stacked =
            parse_modified_peptide("LGGK[UNIMOD:259][UNIMOD:121]AAR[UNIMOD:267]").unwrap();
        let ids: Vec<_> = stacked.modifications.iter().map(|m| m.unimod_id).collect();
        assert_eq!(ids, [Some(259), Some(121), Some(267)]);
    }

    #[test]
    fn rejects_ambiguous_or_unsupported_exact_corpus_sites_at_load() {
        for raw in [
            "ATER[UNIMOD:36]RELLEK",   // ADMA vs SDMA
            "ATERR[UNIMOD:34]ELLEK",   // omega vs delta monomethylarginine
            "AEVH[UNIMOD:34]QR",       // tau vs pi methylhistidine
            "ADKT[UNIMOD:121]NVKAAWG", // non-canonical O-linked Gly-Gly
            "AQ[UNIMOD:28]PEPK",       // pyro-Glu requires the N-terminal Q
            "[UNIMOD:28]EPEPK",
            "[UNIMOD:36]-PEPTIDEK",
            "PEPTIDEL[UNIMOD:188]",
            "PEPTIDER[UNIMOD:259]",
            "PEPTIDEK[UNIMOD:267]",
            "PEPTIDEK[UNIMOD:34][UNIMOD:36]",
            "PEPTIDEK[UNIMOD:1][UNIMOD:121]",
            "K[UNIMOD:121][UNIMOD:2016]AA",
            "K[UNIMOD:2016][UNIMOD:121]AA",
            "K[UNIMOD:121][UNIMOD:737]AA",
            "[UNIMOD:1][UNIMOD:28]QPEPK",
        ] {
            let error = format!("{:#}", parse_modified_peptide(raw).unwrap_err());
            assert!(error.contains(raw), "{raw}: {error}");
            assert!(
                error.contains("not supported") || error.contains("conflicting"),
                "{raw}: {error}"
            );
        }
        // A terminal label and a side-chain remnant occupy distinct amines.
        assert!(parse_modified_peptide("[UNIMOD:2016]-K[UNIMOD:121]AA").is_ok());
        assert!(parse_modified_peptide("[UNIMOD:737]-K[UNIMOD:121]AA").is_ok());
        // Legacy behavior is unchanged: oxidation on W still loads (pseudo fallback).
        assert!(parse_modified_peptide("PEW[UNIMOD:35]K").is_ok());
    }

    #[test]
    fn loader_and_featurizer_carry_exact_corpus_ptms_end_to_end() {
        use crate::foundation::{FoundationConfig, PeptideGraphFeaturizer};

        let supported = [
            "AAVVK[UNIMOD:121]FHPIQGHR",
            "AEVK[UNIMOD:37]QR",
            "AAGE[UNIMOD:34]QVSNMK[UNIMOD:36]",
            "[UNIMOD:28]QPEPTIDEK",
            "LGGK[UNIMOD:259][UNIMOD:121]AAR[UNIMOD:267]",
            "PEPTIDEK[UNIMOD:188]",
        ];
        let rejected = "ATER[UNIMOD:36]RELLEK";
        let mut rows: Vec<&str> = supported.to_vec();
        rows.push(rejected);
        let table = corpus_table(&rows);

        let strict = FoundationTableLoaderConfig::default();
        let error = FoundationDatasetLoader::new(8)
            .load_reader(table.as_bytes(), b'\t', &strict)
            .unwrap_err();
        assert!(format!("{error:#}").contains("UniMod:36"), "{error:#}");

        let lenient = FoundationTableLoaderConfig {
            strict: false,
            ..FoundationTableLoaderConfig::default()
        };
        let report = FoundationDatasetLoader::new(8)
            .load_reader_with_report(table.as_bytes(), b'\t', &lenient)
            .unwrap();
        assert_eq!(report.records.len(), supported.len());
        assert_eq!(report.stats.skipped_error_rows, 1);
        assert!(report.stats.error_examples[0].contains("not supported"));
        assert_eq!(
            report.stats.pseudo_graph_fallback_modification_occurrences,
            0
        );
        assert_eq!(report.stats.exact_graph_modification_occurrences, 9);
        for label in [
            "UniMod:121 GG",
            "UniMod:37 Trimethyl",
            "UniMod:34 Methyl",
            "UniMod:36 Dimethyl",
            "UniMod:28 Gln->pyro-Glu",
            "UniMod:259 Label:13C(6)15N(2)",
            "UniMod:267 Label:13C(6)15N(4)",
            "UniMod:188 Label:13C(6)",
        ] {
            assert!(
                report
                    .stats
                    .exact_graph_unimod_occurrences
                    .contains_key(label),
                "{label}: {:?}",
                report.stats.exact_graph_unimod_occurrences
            );
        }

        let featurizer = PeptideGraphFeaturizer::new(FoundationConfig::default()).unwrap();
        let slim = crate::foundation::slim::PeptideGraphFeaturizer::new(
            crate::foundation::slim::FoundationFeaturizerConfig {
                max_atoms_per_residue: FoundationConfig::default().max_atoms_per_residue,
                ..Default::default()
            },
        )
        .unwrap();
        for record in &report.records {
            let batch = featurizer
                .featurize_data(std::slice::from_ref(&record.peptidoform))
                .unwrap();
            assert_eq!(pseudo_atom_count(&batch), 0, "{:?}", record.peptidoform);
            // The slim adapter featurizer produces identical tensors.
            let slim_input = crate::foundation::slim::PeptidoformInput {
                sequence: record.peptidoform.sequence.clone(),
                modifications: record
                    .peptidoform
                    .modifications
                    .iter()
                    .map(|m| crate::foundation::slim::FoundationModification {
                        residue_index: m.residue_index,
                        mass_delta: m.mass_delta,
                        unimod_id: m.unimod_id,
                        site: match m.site {
                            FoundationModificationSite::Residue(i) => {
                                crate::foundation::slim::FoundationModificationSite::Residue(i)
                            }
                            FoundationModificationSite::NTerm => {
                                crate::foundation::slim::FoundationModificationSite::NTerm
                            }
                            FoundationModificationSite::CTerm => {
                                crate::foundation::slim::FoundationModificationSite::CTerm
                            }
                        },
                    })
                    .collect(),
            };
            let slim_batch = slim.featurize_data(&[slim_input]).unwrap();
            assert_eq!(batch.atom_features, slim_batch.atom_features);
            assert_eq!(batch.adjacency, slim_batch.adjacency);
            assert_eq!(batch.atom_mask, slim_batch.atom_mask);
        }
    }

    #[test]
    fn exact_corpus_ptms_shift_precursor_and_fragment_masses_by_unimod_mass() {
        use crate::foundation::{
            foundation_fragment_cleavage_geometry, foundation_peptidoform_neutral_mass,
        };

        let pairs = [
            (
                "LGGKAAR",
                "LGGK[UNIMOD:259]AAR[UNIMOD:267]",
                8.014_199 + 10.008_269,
            ),
            ("AAVVKFHPIQGHR", "AAVVK[UNIMOD:121]FHPIQGHR", 114.042_927),
            ("AEVKQR", "AEVK[UNIMOD:37]QR", 42.046_95),
            ("QPEPTIDEK", "[UNIMOD:28]QPEPTIDEK", -17.026_549),
            ("PEPTIDEK", "PEPTIDEK[UNIMOD:188]", 6.020_129),
        ];
        for (light, heavy, delta) in pairs {
            let light = parse_modified_peptide(light).unwrap();
            let heavy = parse_modified_peptide(heavy).unwrap();
            let precursor = foundation_peptidoform_neutral_mass(&heavy).unwrap()
                - foundation_peptidoform_neutral_mass(&light).unwrap();
            assert!((precursor - delta).abs() < 1.0e-4, "{precursor} vs {delta}");

            let light_geometry = foundation_fragment_cleavage_geometry(&light).unwrap();
            let heavy_geometry = foundation_fragment_cleavage_geometry(&heavy).unwrap();
            for (l, h) in light_geometry.iter().zip(&heavy_geometry) {
                // Every cleavage partitions the modification mass between b and y.
                let b_shift = h.prefix_mass_da - l.prefix_mass_da;
                let y_shift = h.suffix_with_water_mass_da - l.suffix_with_water_mass_da;
                assert!((b_shift + y_shift - delta).abs() < 1.0e-4);
            }
        }
        // Site-resolved: the K8 label sits on residue 3 of LGGKAAR, so b1..b3
        // carry none of it and b4 carries the whole lysine label; y1 carries Arg10.
        let light =
            foundation_fragment_cleavage_geometry(&parse_modified_peptide("LGGKAAR").unwrap())
                .unwrap();
        let heavy = foundation_fragment_cleavage_geometry(
            &parse_modified_peptide("LGGK[UNIMOD:259]AAR[UNIMOD:267]").unwrap(),
        )
        .unwrap();
        let b = |g: &[crate::foundation::FoundationFragmentCleavageGeometry], i: usize| {
            g[i].prefix_mass_da
        };
        assert!((b(&heavy, 2) - b(&light, 2)).abs() < 1.0e-9);
        assert!((b(&heavy, 3) - b(&light, 3) - 8.014_199).abs() < 1.0e-4);
        let y1 = |g: &[crate::foundation::FoundationFragmentCleavageGeometry]| {
            g.last().unwrap().suffix_with_water_mass_da
        };
        assert!((y1(&heavy) - y1(&light) - 10.008_269).abs() < 1.0e-4);
        // pyro-Glu reduces every b ion and leaves every y ion unchanged.
        let light =
            foundation_fragment_cleavage_geometry(&parse_modified_peptide("QPEPTIDEK").unwrap())
                .unwrap();
        let pyro = foundation_fragment_cleavage_geometry(
            &parse_modified_peptide("Q[UNIMOD:28]PEPTIDEK").unwrap(),
        )
        .unwrap();
        for (l, p) in light.iter().zip(&pyro) {
            assert!((p.prefix_mass_da - l.prefix_mass_da + 17.026_549).abs() < 1.0e-4);
            assert!((p.suffix_with_water_mass_da - l.suffix_with_water_mass_da).abs() < 1.0e-9);
        }
    }

    #[test]
    fn loads_and_groups_long_transition_rows() {
        let table = concat!(
            "ModifiedPeptide\tPrecursorCharge\tFragmentType\tFragmentSeriesNumber\tProductCharge\tLibraryIntensity\tNormalizedRetentionTime\tCCS\tCollisionEnergy\tInstrument\n",
            "PEPTIDEK\t2\tb\t2\t1\t50\t31.5\t410.0\t27\ttimsTOF\n",
            "PEPTIDEK\t2\ty\t3\t1\t100\t31.5\t410.0\t27\ttimsTOF\n",
        );
        let mut loader = FoundationDatasetLoader::new(8);
        let records = loader
            .load_reader(
                table.as_bytes(),
                b'\t',
                &FoundationTableLoaderConfig::default(),
            )
            .unwrap();
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].fragments.len(), 2);
        assert_eq!(records[0].retention_time.normalized, Some(31.5));
        assert_eq!(records[0].retention_time.observed_seconds, None);
        assert_eq!(records[0].ccs, Some(410.0));
        assert_eq!(records[0].context.charge, Some(2));
        assert_eq!(records[0].context.instrument_id, Some(1));
        assert_eq!(records[0].fragments[1].intensity, 1.0);
    }

    #[test]
    fn keeps_normalized_and_observed_retention_time_columns_distinct() {
        let table = concat!(
            "ModifiedPeptide\tPrecursorCharge\tNormalizedRetentionTime\tRetentionTime\n",
            "PEPTIDEK\t2\t31.5\t1800.0\n",
        );
        let mut loader = FoundationDatasetLoader::new(8);
        let records = loader
            .load_reader(
                table.as_bytes(),
                b'\t',
                &FoundationTableLoaderConfig::default(),
            )
            .unwrap();
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].retention_time.normalized, Some(31.5));
        assert_eq!(records[0].retention_time.observed_seconds, Some(1800.0));
    }
}
