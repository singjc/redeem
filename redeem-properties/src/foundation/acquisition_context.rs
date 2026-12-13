//! Structured acquisition context for foundation training records.
//!
//! Free-text instrument labels are replaced by a fixed, ontology-derived *instrument context*
//! vocabulary. Each id names one `(instrument level, MS2 activation, FAIMS)` combination, where the
//! level is a PSI-MS instrument model, an instrument series (`series:q_exactive`), a vendor
//! (`vendor:thermo`) or `unknown`. Every id also carries the ids of its structured components
//! (model, series, vendor, MS2 analyzer, ion mobility, activation, FAIMS) and of a one-step coarser
//! parent (model -> series -> vendor -> unknown).
//!
//! The vocabulary and the per-run lookup table are produced from the datasets' own metadata
//! (SDRF, PRIDE project metadata, search-engine output, raw file names) by
//! `scripts/metadata/acquisition_metadata.py export`. The loader attaches a context id to every
//! record by looking up, in order: the run key (raw file stem), `source:<source id>`, the PRIDE
//! accession found in the source id/path, and `label:<instrument label>`. Missing NCE values are
//! filled from the same table when it knows the run's collision energy.
//!
//! The model consumes the components through a factorized embedding
//! ([`crate::foundation::layers::InstrumentContextEmbedding`]), so contexts that were rare or unseen
//! in training still share the series/vendor/analyzer/activation parameters of related contexts.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

use anyhow::{anyhow, Context, Result};
use serde::{Deserialize, Serialize};

use super::data::FoundationTrainingRecord;

/// Corpus-level acquisition-context configuration (`corpus.acquisition_context` in YAML).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct FoundationAcquisitionContextConfig {
    /// `acquisition_context.tsv`: `key`, `context_key` and `nce` columns.
    pub table: PathBuf,
    /// `instrument_context_vocab.tsv`: fixed context ids, component ids and parent ids.
    pub vocabulary: PathBuf,
    /// Fill a record's missing NCE from the table. Measured NCE values are never overwritten.
    #[serde(default = "default_true")]
    pub fill_missing_nce: bool,
}

fn default_true() -> bool {
    true
}

/// Factorized instrument-context structure stored in the model config and checkpoint metadata.
///
/// Row `i` of `components` lists the component ids of instrument context `i`; component `k` has
/// `component_cardinalities[k]` categories with id zero meaning unknown. `parents[i]` is the
/// one-step coarser context used by hierarchical context dropout; `parents[0] == 0`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct FoundationInstrumentContextSpec {
    pub component_names: Vec<String>,
    pub component_cardinalities: Vec<usize>,
    pub components: Vec<Vec<u32>>,
    pub parents: Vec<u32>,
    /// Context used when a caller names context `i` directly at inference. Bare instrument names
    /// (no activation) map to the instrument's default-activation context, which is what training
    /// records without reported activation carry. Empty means identity.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub inference_ids: Vec<u32>,
}

impl FoundationInstrumentContextSpec {
    /// Number of instrument contexts (must equal `instrument_vocab_size`).
    pub fn len(&self) -> usize {
        self.components.len()
    }

    pub fn is_empty(&self) -> bool {
        self.components.is_empty()
    }

    pub fn validate(&self, instrument_vocab_size: usize) -> std::result::Result<(), String> {
        let k = self.component_names.len();
        if k == 0 || self.component_cardinalities.len() != k {
            return Err("instrument_context needs one cardinality per component".into());
        }
        if self.components.len() != instrument_vocab_size
            || self.parents.len() != instrument_vocab_size
        {
            return Err(format!(
                "instrument_context has {} contexts but instrument_vocab_size is {}",
                self.components.len(),
                instrument_vocab_size
            ));
        }
        if self.parents.first() != Some(&0) {
            return Err("instrument_context context 0 must be its own (unknown) parent".into());
        }
        for (i, row) in self.components.iter().enumerate() {
            if row.len() != k {
                return Err(format!(
                    "instrument_context row {i} has {} components, expected {k}",
                    row.len()
                ));
            }
            for (value, cardinality) in row.iter().zip(&self.component_cardinalities) {
                if *value as usize >= *cardinality {
                    return Err(format!(
                        "instrument_context row {i} component id {value} >= {cardinality}"
                    ));
                }
            }
            if self.parents[i] as usize >= instrument_vocab_size {
                return Err(format!("instrument_context row {i} parent out of range"));
            }
        }
        // Each parent must be strictly coarser: every component it sets equals the child's, and
        // it sets fewer components. This also rules out cycles, so every chain reaches 0.
        // It must also be one hierarchy level up: it drops only the child's finest set level
        // (model, series, vendor) and keeps every coarser level the child sets, so a level is
        // skipped only when the child has no value for it (e.g. a model without a series).
        let set = |row: &[u32]| row.iter().filter(|&&v| v != 0).count();
        let hierarchy: Vec<usize> = ["instrument_model", "series", "vendor"]
            .iter()
            .filter_map(|name| self.component_names.iter().position(|c| c == name))
            .collect();
        for (i, row) in self.components.iter().enumerate().skip(1) {
            let parent = &self.components[self.parents[i] as usize];
            let agrees = parent.iter().zip(row).all(|(&p, &c)| p == 0 || p == c);
            let one_level = match hierarchy.iter().position(|&h| row[h] != 0) {
                Some(finest) => {
                    parent[hierarchy[finest]] == 0
                        && hierarchy[finest + 1..].iter().all(|&h| parent[h] == row[h])
                }
                None => true,
            };
            if self.parents[i] as usize == i || !agrees || !one_level || set(parent) >= set(row) {
                return Err(format!(
                    "instrument_context row {i}: parent {} is not one level coarser",
                    self.parents[i]
                ));
            }
        }
        if !self.inference_ids.is_empty()
            && (self.inference_ids.len() != instrument_vocab_size
                || self
                    .inference_ids
                    .iter()
                    .any(|&id| id as usize >= instrument_vocab_size))
        {
            return Err("instrument_context inference_ids must map every context in range".into());
        }
        Ok(())
    }

    /// Context id to embed when an inference caller names context `id`.
    pub fn inference_id(&self, id: u32) -> u32 {
        self.inference_ids.get(id as usize).copied().unwrap_or(id)
    }

    /// Inference ids that never embed a component the checkpoint did not train (one table).
    /// See [`Self::trained_inference_ids_per_table`].
    pub fn trained_inference_ids(&self, trained: &[bool]) -> std::result::Result<Vec<u32>, String> {
        self.trained_inference_ids_per_table(&[trained.to_vec()])
    }

    /// Inference ids that never embed a component any instrument table did not train.
    ///
    /// `tables[t][i]` says whether context `i` reached instrument table `t` in training (see
    /// [`crate::foundation::layers::trained_instrument_contexts`]). Tables train separately (an
    /// RT-only context trains the encoder's table but not the MS2 specialist's), so coverage is
    /// kept per table: a component value is trained in table `t` when some context trained in
    /// `t` carries it. Context base rows start at zero, so a context whose components are all
    /// trained embeds a sum of trained factors even if it was never seen itself; an untrained
    /// component (e.g. an instrument model held out of training) would add its random initial
    /// factor row. Each context's current inference id walks its parent chain until every
    /// component it sets is trained in every table; context 0 (unknown) always qualifies.
    /// Returns one inference id per context.
    pub fn trained_inference_ids_per_table(
        &self,
        tables: &[Vec<bool>],
    ) -> std::result::Result<Vec<u32>, String> {
        if let Some(bad) = tables.iter().find(|t| t.len() != self.len()) {
            return Err(format!(
                "{} trained flags for {} instrument contexts",
                bad.len(),
                self.len()
            ));
        }
        // coverage[t][k][v]: component k value v trained in table t.
        let coverage: Vec<Vec<Vec<bool>>> = tables
            .iter()
            .map(|trained| {
                let mut values: Vec<Vec<bool>> = self
                    .component_cardinalities
                    .iter()
                    .map(|&n| {
                        let mut seen = vec![false; n];
                        seen[0] = true;
                        seen
                    })
                    .collect();
                for (row, _) in self.components.iter().zip(trained).filter(|(_, &t)| t) {
                    for (k, &value) in row.iter().enumerate() {
                        values[k][value as usize] = true;
                    }
                }
                values
            })
            .collect();
        let usable = |id: usize| {
            coverage.iter().all(|values| {
                self.components[id]
                    .iter()
                    .enumerate()
                    .all(|(k, &value)| values[k][value as usize])
            })
        };
        Ok((0..self.len() as u32)
            .map(|i| {
                let mut id = self.inference_id(i) as usize;
                while id != 0 && !usable(id) {
                    id = self.parents[id] as usize;
                }
                id as u32
            })
            .collect())
    }
}

/// Fixed instrument-context vocabulary loaded from `instrument_context_vocab.tsv`.
#[derive(Debug, Clone)]
pub struct InstrumentContextVocabulary {
    keys: Vec<String>,
    by_key: HashMap<String, u32>,
    spec: FoundationInstrumentContextSpec,
}

impl InstrumentContextVocabulary {
    /// Parse the vocabulary TSV. Component columns are the `*_id` columns after `parent_id`.
    pub fn from_tsv(path: &Path) -> Result<Self> {
        let reader = BufReader::new(
            File::open(path)
                .with_context(|| format!("open instrument context vocabulary {path:?}"))?,
        );
        Self::from_reader(reader)
            .with_context(|| format!("parse instrument context vocabulary {path:?}"))
    }

    pub fn from_reader(reader: impl BufRead) -> Result<Self> {
        let mut lines = reader.lines();
        let header: Vec<String> = lines
            .next()
            .ok_or_else(|| anyhow!("empty vocabulary"))??
            .split('\t')
            .map(str::to_owned)
            .collect();
        let col = |name: &str| {
            header
                .iter()
                .position(|h| h == name)
                .ok_or_else(|| anyhow!("vocabulary is missing column '{name}'"))
        };
        let (id_col, key_col, parent_col) = (col("id")?, col("key")?, col("parent_id")?);
        let inference_col = header.iter().position(|h| h == "inference_id");
        let component_cols: Vec<(usize, String)> = header
            .iter()
            .enumerate()
            .filter(|(i, h)| *i > parent_col && h.ends_with("_id") && *h != "inference_id")
            .map(|(i, h)| (i, h.trim_end_matches("_id").to_owned()))
            .collect();
        if component_cols.is_empty() {
            anyhow::bail!("vocabulary has no component id columns");
        }
        let mut keys = Vec::new();
        let mut components = Vec::new();
        let mut parents = Vec::new();
        let mut inference_ids = Vec::new();
        for (line_no, line) in lines.enumerate() {
            let line = line?;
            if line.trim().is_empty() {
                continue;
            }
            let fields: Vec<&str> = line.split('\t').collect();
            let get = |i: usize| fields.get(i).copied().unwrap_or("");
            let id: usize = get(id_col)
                .parse()
                .with_context(|| format!("row {}: bad id", line_no + 2))?;
            if id != keys.len() {
                anyhow::bail!(
                    "row {}: ids must be dense and ordered (got {id})",
                    line_no + 2
                );
            }
            keys.push(get(key_col).to_owned());
            parents.push(
                get(parent_col)
                    .parse::<u32>()
                    .with_context(|| format!("row {}: bad parent_id", line_no + 2))?,
            );
            if let Some(col) = inference_col {
                inference_ids.push(
                    get(col)
                        .parse::<u32>()
                        .with_context(|| format!("row {}: bad inference_id", line_no + 2))?,
                );
            }
            components.push(
                component_cols
                    .iter()
                    .map(|(i, _)| {
                        get(*i)
                            .parse::<u32>()
                            .with_context(|| format!("row {}: bad component id", line_no + 2))
                    })
                    .collect::<Result<Vec<_>>>()?,
            );
        }
        let component_cardinalities = (0..component_cols.len())
            .map(|k| {
                components
                    .iter()
                    .map(|row: &Vec<u32>| row[k] as usize + 1)
                    .max()
                    .unwrap_or(1)
            })
            .collect();
        let spec = FoundationInstrumentContextSpec {
            component_names: component_cols.into_iter().map(|(_, name)| name).collect(),
            component_cardinalities,
            components,
            parents,
            inference_ids,
        };
        spec.validate(keys.len()).map_err(|e| anyhow!(e))?;
        if keys.first().map(String::as_str) != Some("unknown") {
            anyhow::bail!("instrument context id 0 must be 'unknown'");
        }
        let by_key = keys
            .iter()
            .enumerate()
            .map(|(i, k)| (k.clone(), i as u32))
            .collect::<HashMap<_, _>>();
        if by_key.len() != keys.len() {
            anyhow::bail!("instrument context keys must be unique");
        }
        Ok(Self { keys, by_key, spec })
    }

    pub fn keys(&self) -> &[String] {
        &self.keys
    }

    pub fn id(&self, key: &str) -> Option<u32> {
        self.by_key.get(key).copied()
    }

    pub fn spec(&self) -> &FoundationInstrumentContextSpec {
        &self.spec
    }
}

/// One resolved table entry.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AcquisitionContextEntry {
    pub context_id: u32,
    pub nce: Option<f32>,
}

/// Lookup table from run/source/accession/label keys to instrument contexts.
#[derive(Debug, Clone, Default)]
pub struct AcquisitionContextTable {
    entries: HashMap<String, AcquisitionContextEntry>,
}

/// Which key level matched a record.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AcquisitionContextMatch {
    Run,
    Source,
    Accession,
    Label,
}

impl AcquisitionContextTable {
    pub fn from_tsv(path: &Path, vocabulary: &InstrumentContextVocabulary) -> Result<Self> {
        let reader = BufReader::new(
            File::open(path).with_context(|| format!("open acquisition context {path:?}"))?,
        );
        Self::from_reader(reader, vocabulary)
            .with_context(|| format!("parse acquisition context {path:?}"))
    }

    /// Parse the exporter's TSV (Python `csv` dialect: tab-delimited, double-quoted fields with
    /// doubled quotes when a value needs quoting).
    pub fn from_reader(
        reader: impl BufRead,
        vocabulary: &InstrumentContextVocabulary,
    ) -> Result<Self> {
        let mut tsv = csv::ReaderBuilder::new()
            .delimiter(b'\t')
            .has_headers(true)
            .flexible(true)
            .from_reader(reader);
        let header = tsv.headers()?.clone();
        let col = |name: &str| {
            header
                .iter()
                .position(|h| h == name)
                .ok_or_else(|| anyhow!("acquisition context table is missing column '{name}'"))
        };
        let (key_col, context_col, nce_col) = (col("key")?, col("context_key")?, col("nce")?);
        let mut entries = HashMap::new();
        for (row_no, row) in tsv.records().enumerate() {
            let row = row?;
            let get = |i: usize| row.get(i).unwrap_or("").trim();
            if row.iter().all(|field| field.trim().is_empty()) {
                continue;
            }
            let context_key = get(context_col);
            let context_id = vocabulary.id(context_key).ok_or_else(|| {
                anyhow!(
                    "row {}: context_key '{context_key}' is not in the vocabulary",
                    row_no + 2
                )
            })?;
            let nce = match get(nce_col) {
                "" => None,
                text => Some(
                    text.parse::<f32>()
                        .with_context(|| format!("row {}: bad nce", row_no + 2))?,
                )
                .filter(|v| v.is_finite()),
            };
            entries.insert(
                get(key_col).to_owned(),
                AcquisitionContextEntry { context_id, nce },
            );
        }
        Ok(Self { entries })
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Resolve one record: accession-qualified run key (`<pxd>/<run>`, emitted for raw-file
    /// names that independent datasets reuse), run key, `source:<id>`, accession, then
    /// instrument label.
    pub fn lookup(
        &self,
        run_id: Option<&str>,
        source_key: &str,
        accession: Option<&str>,
        instrument_label: Option<&str>,
    ) -> Option<(AcquisitionContextEntry, AcquisitionContextMatch)> {
        let run_key = run_id.map(acquisition_run_key);
        if let Some(entry) = accession.zip(run_key.as_deref()).and_then(|(acc, run)| {
            self.entries
                .get(&format!("{}/{run}", acc.to_ascii_lowercase()))
        }) {
            return Some((*entry, AcquisitionContextMatch::Run));
        }
        if let Some(entry) = run_key.and_then(|k| self.entries.get(&k)) {
            return Some((*entry, AcquisitionContextMatch::Run));
        }
        if let Some(entry) = self.entries.get(source_key) {
            return Some((*entry, AcquisitionContextMatch::Source));
        }
        if let Some(entry) = accession.and_then(|a| self.entries.get(&a.to_ascii_lowercase())) {
            return Some((*entry, AcquisitionContextMatch::Accession));
        }
        instrument_label
            .map(|label| format!("label:{}", label.trim().to_lowercase()))
            .and_then(|k| self.entries.get(&k))
            .map(|entry| (*entry, AcquisitionContextMatch::Label))
    }
}

/// Run key shared with the Python exporter: lowercase basename, `#scan=...` and one vendor/
/// open-format extension removed.
pub fn acquisition_run_key(run_id: &str) -> String {
    let base = run_id.trim().rsplit(['/', '\\']).next().unwrap_or("");
    let base = base.split("#scan=").next().unwrap_or(base);
    let lower = base.to_lowercase();
    for ext in [
        ".raw", ".d", ".wiff", ".wiff2", ".mzml", ".mzxml", ".mgf", ".tdf", ".zip", ".gz",
    ] {
        if let Some(stem) = lower.strip_suffix(ext) {
            return stem.to_owned();
        }
    }
    lower
}

/// First `PXD` + six digits in the text, uppercased.
pub fn pride_accession(text: &str) -> Option<String> {
    // Byte-level scan: the match is pure ASCII, so non-ASCII text never splits a character.
    text.as_bytes().windows(9).find_map(|w| {
        (w[..3].eq_ignore_ascii_case(b"pxd") && w[3..].iter().all(u8::is_ascii_digit))
            .then(|| String::from_utf8_lossy(w).to_ascii_uppercase())
    })
}

/// Per-source counts of how records were matched.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AcquisitionContextApplyStats {
    pub run: usize,
    pub source: usize,
    pub accession: usize,
    pub label: usize,
    pub unknown: usize,
    pub nce_filled: usize,
}

/// Replace each record's instrument id/name with its structured context and fill missing NCE.
pub fn apply_acquisition_context(
    records: &mut [FoundationTrainingRecord],
    source_id: &str,
    source_path: &Path,
    table: &AcquisitionContextTable,
    vocabulary: &InstrumentContextVocabulary,
    fill_missing_nce: bool,
) -> AcquisitionContextApplyStats {
    let source_key = format!("source:{source_id}");
    let accession = pride_accession(&format!("{source_id} {}", source_path.display()));
    let mut stats = AcquisitionContextApplyStats::default();
    for record in records {
        let found = table.lookup(
            record.run_id.as_deref(),
            &source_key,
            accession.as_deref(),
            record.context.instrument_name.as_deref(),
        );
        let (context_id, nce) = match found {
            Some((entry, how)) => {
                match how {
                    AcquisitionContextMatch::Run => stats.run += 1,
                    AcquisitionContextMatch::Source => stats.source += 1,
                    AcquisitionContextMatch::Accession => stats.accession += 1,
                    AcquisitionContextMatch::Label => stats.label += 1,
                }
                (entry.context_id, entry.nce)
            }
            None => {
                stats.unknown += 1;
                (0, None)
            }
        };
        record.context.instrument_id = Some(context_id);
        record.context.instrument_name = Some(vocabulary.keys()[context_id as usize].clone());
        if fill_missing_nce && record.context.nce.is_none() {
            if let Some(nce) = nce {
                record.context.nce = Some(nce);
                stats.nce_filled += 1;
            }
        }
    }
    stats
}

#[cfg(test)]
mod tests {
    use super::*;

    pub(crate) const VOCAB: &str =
        "id\tkey\tparent_id\tinstrument_model_id\tseries_id\tvendor_id\tactivation_id\tlevel\n\
0\tunknown\t0\t0\t0\t0\t0\tunknown\n\
1\tunknown|hcd\t0\t0\t0\t0\t1\tunknown\n\
2\tvendor:thermo|hcd\t1\t0\t0\t1\t1\tvendor:thermo\n\
3\tseries:q_exactive|hcd\t2\t0\t1\t1\t1\tseries:q_exactive\n\
4\tQ Exactive HF|hcd\t3\t2\t1\t1\t1\tQ Exactive HF\n";

    fn vocab() -> InstrumentContextVocabulary {
        InstrumentContextVocabulary::from_reader(VOCAB.as_bytes()).unwrap()
    }

    #[test]
    fn vocabulary_parses_components_and_parents() {
        let v = vocab();
        assert_eq!(v.keys().len(), 5);
        assert_eq!(v.id("Q Exactive HF|hcd"), Some(4));
        let spec = v.spec();
        assert_eq!(
            spec.component_names,
            ["instrument_model", "series", "vendor", "activation"]
        );
        assert_eq!(spec.component_cardinalities, [3, 2, 2, 2]);
        assert_eq!(spec.components[4], [2, 1, 1, 1]);
        assert_eq!(spec.parents, [0, 0, 1, 2, 3]);
        assert!(spec.validate(5).is_ok());
        assert!(spec.validate(6).is_err());
    }

    #[test]
    fn trained_inference_ids_skip_untrained_components() {
        // Series 1 is carried only by contexts 3 and 4: with both untrained, both fall back to
        // the vendor context.
        let mut spec = vocab().spec().clone();
        let trained = [true, true, true, false, false];
        assert_eq!(
            spec.trained_inference_ids(&trained).unwrap(),
            [0, 1, 2, 2, 2]
        );
        // With the series trained, the untrained Q Exactive HF model falls back to its series.
        let trained = [true, true, true, true, false];
        assert_eq!(
            spec.trained_inference_ids(&trained).unwrap(),
            [0, 1, 2, 3, 3]
        );
        let all = [true; 5];
        assert_eq!(spec.trained_inference_ids(&all).unwrap(), [0, 1, 2, 3, 4]);
        // An existing alias is kept when its target is usable, and coarsened when it is not.
        spec.inference_ids = vec![0, 4, 2, 3, 4];
        assert_eq!(spec.trained_inference_ids(&all).unwrap(), [0, 4, 2, 3, 4]);
        assert_eq!(
            spec.trained_inference_ids(&trained).unwrap(),
            [0, 3, 2, 3, 3]
        );
        // A context that was never trained but whose components all were is kept.
        let mut spec = vocab().spec().clone();
        spec.components.push(vec![1, 1, 1, 1]);
        spec.parents.push(3);
        spec.component_cardinalities = vec![3, 2, 2, 2];
        let trained = [true, true, true, true, false, false];
        assert_eq!(
            spec.trained_inference_ids(&trained).unwrap()[5],
            3,
            "model 1 untrained"
        );
        let trained = [true, true, true, true, true, false];
        assert_eq!(spec.trained_inference_ids(&trained).unwrap()[5], 3);
        spec.components[4] = vec![1, 1, 1, 1];
        assert_eq!(
            spec.trained_inference_ids(&trained).unwrap()[5],
            5,
            "model 1 trained via 4"
        );
        assert!(spec.trained_inference_ids(&[true; 4]).is_err());
    }

    #[test]
    fn per_table_coverage_is_required_in_every_table() {
        // Context 4 (Q Exactive HF) trains the encoder table but, with RT labels only, never the
        // MS2 table: its model component is untrained there, so it falls back to its series,
        // which both tables trained (through context 3).
        let spec = vocab().spec().clone();
        let encoder = vec![true, true, true, true, true];
        let ms2 = vec![true, true, true, true, false];
        assert_eq!(
            spec.trained_inference_ids_per_table(&[encoder.clone(), ms2.clone()])
                .unwrap(),
            [0, 1, 2, 3, 3]
        );
        // Unseen combinations stay when each of their components is covered in every table.
        let mut spec5 = spec.clone();
        spec5.components.push(vec![2, 1, 1, 0]);
        spec5.parents.push(0);
        let (mut e, mut m) = (encoder, ms2);
        e.push(false);
        m.push(false);
        m[4] = true;
        assert_eq!(
            spec5.trained_inference_ids_per_table(&[e, m]).unwrap()[5],
            5
        );
        assert!(spec
            .trained_inference_ids_per_table(&[vec![true; 4]])
            .is_err());
    }

    #[test]
    fn vocabulary_rejects_sparse_ids() {
        let bad = VOCAB.replace("\n4\t", "\n7\t");
        assert!(InstrumentContextVocabulary::from_reader(bad.as_bytes()).is_err());
    }

    #[test]
    fn inference_ids_are_read_and_not_treated_as_components() {
        let with_alias = "id\tkey\tparent_id\tinference_id\tinstrument_model_id\tactivation_id\n\
0\tunknown\t0\t0\t0\t0\n\
1\tQ Exactive HF\t0\t2\t1\t0\n\
2\tQ Exactive HF|hcd\t0\t2\t1\t1\n";
        let v = InstrumentContextVocabulary::from_reader(with_alias.as_bytes()).unwrap();
        let spec = v.spec();
        assert_eq!(spec.component_names, ["instrument_model", "activation"]);
        assert_eq!(spec.inference_ids, [0, 2, 2]);
        assert_eq!(spec.inference_id(1), 2);
        assert_eq!(vocab().spec().inference_id(3), 3);
        let bad = with_alias.replace("\t2\t1\t0\n", "\t9\t1\t0\n");
        assert!(InstrumentContextVocabulary::from_reader(bad.as_bytes()).is_err());
    }

    #[test]
    fn run_keys_match_python_exporter() {
        assert_eq!(
            acquisition_run_key("20120611_EXQ1_MiBa_SA_HCT116_SILAC_1#scan=63508"),
            "20120611_exq1_miba_sa_hct116_silac_1"
        );
        assert_eq!(acquisition_run_key("C:\\data\\Run_A.raw"), "run_a");
        assert_eq!(acquisition_run_key("/x/y/sample_1_123.d"), "sample_1_123");
        assert_eq!(
            acquisition_run_key("fetal_gut_gel_velos_72.mgf"),
            "fetal_gut_gel_velos_72"
        );
        assert_eq!(
            pride_accession("v4_pxd000394_ms2_b77c"),
            Some("PXD000394".into())
        );
        assert_eq!(
            pride_accession("/datasets/PXD034128/11min_lib.tsv"),
            Some("PXD034128".into())
        );
        assert_eq!(pride_accession("phl004_s32.csv"), None);
    }

    #[test]
    fn lookup_order_and_application() {
        let v = vocab();
        let table_text = "key\taccession\tcontext_key\tnce\n\
run_a\tPXD000001\tQ Exactive HF|hcd\t27\n\
source:lib\t\tseries:q_exactive|hcd\t\n\
pxd000002\tPXD000002\tvendor:thermo|hcd\t30\n\
label:q exactive hf\t\tQ Exactive HF|hcd\t\n";
        let table = AcquisitionContextTable::from_reader(table_text.as_bytes(), &v).unwrap();
        let hit = |run: Option<&str>, src: &str, acc: Option<&str>, label: Option<&str>| {
            table
                .lookup(run, src, acc, label)
                .map(|(e, how)| (e.context_id, how))
        };
        assert_eq!(
            hit(Some("Run_A#scan=1"), "source:lib", None, None),
            Some((4, AcquisitionContextMatch::Run))
        );
        assert_eq!(
            hit(Some("other"), "source:lib", None, None),
            Some((3, AcquisitionContextMatch::Source))
        );
        assert_eq!(
            hit(None, "source:x", Some("PXD000002"), None),
            Some((2, AcquisitionContextMatch::Accession))
        );
        assert_eq!(
            hit(None, "source:x", None, Some(" Q Exactive HF ")),
            Some((4, AcquisitionContextMatch::Label))
        );
        assert_eq!(hit(None, "source:x", None, Some("mystery")), None);

        let mut record = FoundationTrainingRecord {
            peptidoform: crate::foundation::PeptidoformInput::unmodified("PEPTIDE"),
            retention_time: Default::default(),
            ccs: None,
            fragments: Vec::new(),
            observed_spectrum_peaks: Vec::new(),
            context: Default::default(),
            run_id: Some("run_a".into()),
        };
        record.context.instrument_name = Some("raw label".into());
        let mut unknown = record.clone();
        unknown.run_id = Some("zzz".into());
        let mut measured = record.clone();
        measured.context.nce = Some(33.0);
        let mut records = vec![record, unknown, measured];
        let stats = apply_acquisition_context(
            &mut records,
            "v4_pxd000009_rt",
            Path::new("/x"),
            &table,
            &v,
            true,
        );
        assert_eq!(
            stats,
            AcquisitionContextApplyStats {
                run: 2,
                unknown: 1,
                nce_filled: 1,
                ..Default::default()
            }
        );
        assert_eq!(records[0].context.instrument_id, Some(4));
        assert_eq!(
            records[0].context.instrument_name.as_deref(),
            Some("Q Exactive HF|hcd")
        );
        assert_eq!(records[0].context.nce, Some(27.0));
        assert_eq!(
            (
                records[1].context.instrument_id,
                records[1].context.instrument_name.as_deref()
            ),
            (Some(0), Some("unknown"))
        );
        assert_eq!(records[2].context.nce, Some(33.0));
    }

    #[test]
    fn unknown_context_key_is_an_error() {
        let table_text = "key\tcontext_key\tnce\nrun_a\tNot A Key\t\n";
        assert!(AcquisitionContextTable::from_reader(table_text.as_bytes(), &vocab()).is_err());
    }

    #[test]
    fn table_reads_quoted_fields_and_accession_qualified_runs() {
        // Python csv quotes fields containing quotes and doubles the inner quote.
        let table_text = "key\tcontext_key\tnce\n\
\"source:test\"\"lib\"\tseries:q_exactive|hcd\t\n\
pxd000001/run1\tQ Exactive HF|hcd\t28\n\
pxd000002/run1\tvendor:thermo|hcd\t\n";
        let table = AcquisitionContextTable::from_reader(table_text.as_bytes(), &vocab()).unwrap();
        let hit = |run: Option<&str>, src: &str, acc: Option<&str>| {
            table
                .lookup(run, src, acc, None)
                .map(|(e, how)| (e.context_id, how))
        };
        assert_eq!(
            hit(None, "source:test\"lib", None),
            Some((3, AcquisitionContextMatch::Source))
        );
        assert_eq!(
            hit(Some("Run1.raw"), "source:x", Some("PXD000001")),
            Some((4, AcquisitionContextMatch::Run))
        );
        assert_eq!(
            hit(Some("run1"), "source:x", Some("PXD000002")),
            Some((2, AcquisitionContextMatch::Run))
        );
        // A bare run key is never emitted for names reused by independent datasets.
        assert_eq!(hit(Some("run1"), "source:x", Some("PXD000003")), None);
    }

    #[test]
    fn accession_search_is_utf8_safe() {
        assert_eq!(
            pride_accession("é /PXD000001/lib.tsv"),
            Some("PXD000001".into())
        );
        assert_eq!(pride_accession("éééééééé"), None);
        assert_eq!(pride_accession("v4_pxd054343_rt"), Some("PXD054343".into()));
        assert_eq!(pride_accession("pxd12345"), None);
    }

    #[test]
    fn validation_rejects_non_coarser_parents_and_cycles() {
        let mut spec = vocab().spec().clone();
        assert!(spec.validate(5).is_ok());
        // unknown|hcd pointing at the more specific vendor row.
        spec.parents[1] = 2;
        assert!(spec.validate(5).is_err());
        let mut cycle = vocab().spec().clone();
        cycle.parents[3] = 4;
        cycle.parents[4] = 3;
        assert!(cycle.validate(5).is_err());
        let mut self_parent = vocab().spec().clone();
        self_parent.parents[2] = 2;
        assert!(self_parent.validate(5).is_err());
        // Q Exactive HF|hcd skipping series:q_exactive|hcd straight to vendor:thermo|hcd.
        let mut skip = vocab().spec().clone();
        skip.parents[4] = 2;
        assert!(skip.validate(5).is_err());
        // A model without a series may coarsen straight to its vendor.
        let mut no_series = vocab().spec().clone();
        no_series.components[4][1] = 0;
        no_series.parents[4] = 2;
        assert!(no_series.validate(5).is_ok());
    }

    #[test]
    fn trained_contexts_are_non_zero_base_rows() {
        use crate::foundation::layers::trained_instrument_contexts;
        use candle_core::{DType, Device, Tensor};
        let spec = vocab().spec().clone();
        let dev = Device::Cpu;
        let mut base = vec![0f32; 10];
        base[2 * 2] = 0.5; // context 2
        base[2 * 4 + 1] = -1e-3; // context 4
        let mut tensors: HashMap<String, Tensor> = HashMap::new();
        assert_eq!(trained_instrument_contexts(&tensors, 5).unwrap(), None);
        tensors.insert(
            "a.context.instrument.weight".into(),
            Tensor::from_vec(base, (5, 2), &dev).unwrap(),
        );
        tensors.insert(
            "a.context.instrument.factor0.weight".into(),
            Tensor::ones((3, 2), DType::F32, &dev).unwrap(),
        );
        // A plain (unfactorized) table is not an instrument-context table and is ignored.
        tensors.insert(
            "b.other.weight".into(),
            Tensor::ones((5, 2), DType::F32, &dev).unwrap(),
        );
        let tables = trained_instrument_contexts(&tensors, 5).unwrap().unwrap();
        assert_eq!(
            tables,
            [(
                "a.context.instrument".to_string(),
                vec![false, false, true, false, true]
            )]
        );
        // A second table keeps its own flags.
        let mut other = vec![0f32; 10];
        other[0] = 1.0;
        tensors.insert(
            "c.ms2_instrument_embedding.weight".into(),
            Tensor::from_vec(other, (5, 2), &dev).unwrap(),
        );
        tensors.insert(
            "c.ms2_instrument_embedding.factor0.weight".into(),
            Tensor::ones((3, 2), DType::F32, &dev).unwrap(),
        );
        let tables = trained_instrument_contexts(&tensors, 5).unwrap().unwrap();
        assert_eq!(tables.len(), 2);
        assert_eq!(tables[1].0, "c.ms2_instrument_embedding");
        assert_eq!(tables[1].1, [true, false, false, false, false]);
        let flags: Vec<Vec<bool>> = tables.into_iter().map(|(_, t)| t).collect();
        // Table c trained only context 0: no component value is covered there, so every
        // context falls back to unknown although table a covers them all.
        assert_eq!(
            spec.trained_inference_ids_per_table(&flags).unwrap(),
            [0, 0, 0, 0, 0]
        );
        assert_eq!(
            spec.trained_inference_ids(&flags[0]).unwrap(),
            [0, 1, 2, 3, 4]
        );
        // A table no context ever trained is unused and is not reported.
        tensors.insert(
            "d.instrument_embedding.weight".into(),
            Tensor::zeros((5, 2), DType::F32, &dev).unwrap(),
        );
        tensors.insert(
            "d.instrument_embedding.factor0.weight".into(),
            Tensor::ones((3, 2), DType::F32, &dev).unwrap(),
        );
        assert_eq!(
            trained_instrument_contexts(&tensors, 5)
                .unwrap()
                .unwrap()
                .len(),
            2
        );
        assert!(trained_instrument_contexts(&tensors, 6).is_err());
    }

    #[test]
    fn fold_requires_factors_and_is_atomic() {
        use crate::foundation::layers::fold_instrument_context_tensors;
        use candle_core::{Device, Tensor};
        let spec = vocab().spec().clone();
        let dev = Device::Cpu;
        let base = Tensor::zeros((5, 2), candle_core::DType::F32, &dev).unwrap();
        // A structured table exported without any factors must not pass as a plain table.
        let mut only_base: HashMap<String, Tensor> = [(
            "peptide.context.instrument.weight".to_string(),
            base.clone(),
        )]
        .into();
        assert!(fold_instrument_context_tensors(&mut only_base, &spec, true).is_err());
        // Missing factor 1: nothing is removed, so a corrected retry still works.
        let mut partial: HashMap<String, Tensor> = [
            (
                "t.ms2_instrument_embedding.weight".to_string(),
                base.clone(),
            ),
            (
                "t.ms2_instrument_embedding.factor0.weight".to_string(),
                Tensor::ones((3, 2), candle_core::DType::F32, &dev).unwrap(),
            ),
        ]
        .into();
        assert!(fold_instrument_context_tensors(&mut partial, &spec, true).is_err());
        assert_eq!(partial.len(), 2);
        for k in 1..4 {
            let rows = spec.component_cardinalities[k];
            partial.insert(
                format!("t.ms2_instrument_embedding.factor{k}.weight"),
                Tensor::ones((rows, 2), candle_core::DType::F32, &dev).unwrap(),
            );
        }
        assert_eq!(
            fold_instrument_context_tensors(&mut partial, &spec, false).unwrap(),
            1
        );
        assert_eq!(partial.len(), 1);
        let table = partial["t.ms2_instrument_embedding.weight"]
            .to_vec2::<f32>()
            .unwrap();
        // Context 4 sets all four components; context 0 reads only the zero (unknown) rows.
        assert_eq!(table[4], vec![4.0, 4.0]);
        assert_eq!(table[0], vec![4.0, 4.0]);
    }

    #[test]
    fn factorized_embedding_matches_folded_table() {
        use crate::foundation::layers::{
            fold_instrument_context_tensors, InstrumentContextEmbedding,
        };
        use candle_core::{DType, Device, Module, Tensor};
        use candle_nn::{VarBuilder, VarMap};

        let spec = vocab().spec().clone();
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &Device::Cpu);
        let embedding = InstrumentContextEmbedding::new(5, 3, Some(&spec), vb.pp("ctx")).unwrap();
        // Shared components: contexts 3 and 4 differ only in the model component.
        let ids = Tensor::new(&[4u32, 3, 0, 4], &Device::Cpu).unwrap();
        let out = embedding.forward(&ids).unwrap().to_vec2::<f32>().unwrap();
        assert_eq!(out[0], out[3]);
        assert_ne!(out[0], out[1]);
        let mut tensors: HashMap<String, Tensor> = varmap
            .data()
            .lock()
            .unwrap()
            .iter()
            .map(|(name, var)| (name.clone(), var.as_tensor().clone()))
            .collect();
        assert_eq!(tensors.len(), 1 + spec.component_cardinalities.len());
        assert_eq!(
            fold_instrument_context_tensors(&mut tensors, &spec, true).unwrap(),
            1
        );
        assert_eq!(tensors.keys().collect::<Vec<_>>(), vec!["ctx.weight"]);
        let table = tensors["ctx.weight"].to_vec2::<f32>().unwrap();
        for (row, id) in out.iter().zip([4usize, 3, 0, 4]) {
            for (a, b) in row.iter().zip(&table[id]) {
                assert!((a - b).abs() < 1e-6);
            }
        }
        // Inference aliases are baked into the exported table: row 2 reads context 4.
        let mut aliased_spec = spec.clone();
        aliased_spec.inference_ids = vec![0, 1, 4, 3, 4];
        let mut aliased: HashMap<String, Tensor> = varmap
            .data()
            .lock()
            .unwrap()
            .iter()
            .map(|(name, var)| (name.clone(), var.as_tensor().clone()))
            .collect();
        fold_instrument_context_tensors(&mut aliased, &aliased_spec, true).unwrap();
        let aliased = aliased["ctx.weight"].to_vec2::<f32>().unwrap();
        assert_eq!(aliased[2], table[4]);
        assert_eq!(aliased[3], table[3]);
        // Without a spec the layer is the historical single table.
        let plain_map = VarMap::new();
        let vb = VarBuilder::from_varmap(&plain_map, DType::F32, &Device::Cpu);
        InstrumentContextEmbedding::new(5, 3, None, vb.pp("ctx")).unwrap();
        assert_eq!(
            plain_map.data().lock().unwrap().keys().collect::<Vec<_>>(),
            vec!["ctx.weight"]
        );
    }
}
