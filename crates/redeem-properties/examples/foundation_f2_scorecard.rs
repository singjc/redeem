//! F2-A unified scorecard: fixed, source-stratified Validation cohort with per-record
//! RT / CCS / MS2 predictions for unified FoundationModel checkpoints.
//!
//! The cohort excludes the first 2,048 Validation ordinals (used by F1 and unified selection).
//! Per source and per task, up to PER_TASK labelled records are drawn with a fixed seed.
//! Never scores TEST or any other partition. Note: the full corpus is loaded, so harmonized
//! RT labels of Test-assigned records are read into memory (reported as `test_labels_read`).
//!
//! F2-D: env `F2_PARTITION=train` switches `select` and the `score` guard to the TRAIN
//! partition (no prefix exclusion). Default and any other value stay Validation. The
//! benchmark `Test` partition is the protected TRAIN-HOLDOUT and can never be selected.
//!
//! usage:
//!   foundation_f2_scorecard select RUN.yaml RUN_SHA256 CORPUS_FNV BENCHMARK_FNV SEED PER_TASK > cohort.tsv
//!   foundation_f2_scorecard score  RUN.yaml RUN_SHA256 CORPUS_FNV BENCHMARK_FNV COHORT.tsv LABEL=CKPT...
//!   foundation_f2_scorecard meta   RUN.yaml RUN_SHA256 CORPUS_FNV BENCHMARK_FNV COHORT.tsv > meta.tsv
//!   foundation_f2_scorecard targets RUN.yaml RUN_SHA256 CORPUS_FNV BENCHMARK_FNV COHORT.tsv > targets.tsv
//!   foundation_f2_scorecard --self-test
//!
//! `F2_STRATIFY=family`: `select` samples PER_TASK records per (dataset family, task), where the
//! family is `v4_pxd<digits>` for imported sources, else the source id without a trailing
//! `_<rt|ms2|ccs>_<16 hex>` per-run suffix. Corpora with
//! thousands of per-run sources then get one stratum per dataset. Unset = per source (historical).
//!
//! `F2_REMAP_INSTRUMENTS=1`: `score` maps each record's instrument to the checkpoint's own
//! instrument vocabulary by name (unknown names -> id 0), so checkpoints trained on a different
//! corpus are not fed untrained embedding rows. Unset = corpus ids as-is (historical).
//!
//! `F2_META_OUT=PATH`: `score` also writes the `meta` table for its cohort to PATH (one corpus
//! load). `F2_SKIP_UNLOADABLE=1`: unloadable checkpoints are reported and skipped.
//!
//! Structured acquisition context: when the run YAML has `corpus.acquisition_context`, or env
//! `F2_ACQ_CONTEXT=EXPORT_DIR` names an `acquisition_metadata.py export` directory, checkpoints
//! whose config carries an `instrument_context` are fed each record's context key (and the
//! sidecar NCE where the record has none), exactly as in training. Other checkpoints keep the
//! source-native instrument labels. `meta` gains `context_key`/`context_nce` columns.
//!
//! `F2_CONTEXT_ABLATION=full,no_nce,series,vendor,unknown,fallback`: `score` predicts every checkpoint once
//! per listed mode, hiding what a caller may not know: `no_nce` drops the NCE, `series`/`vendor`
//! coarsen a structured context along its parent chain, and `unknown` sends only the peptide and
//! charge. `fallback` keeps the full context but resolves it through the checkpoint's
//! `inference_ids`, as for a caller naming it (see `foundation_context_fallback`). Rows of mode M
//! are labelled `LABEL@M` (`full` keeps `LABEL`). Series/vendor/fallback are skipped for
//! free-text checkpoints. Unset = `full` (historical).
//!
//! `meta` writes one row per cohort record: sequence, length, modifications, charge, NCE,
//! instrument and precursor m/z, for stratified analysis of `score` output.
//!
//! `F2_CCS_ALIGNMENT=ccs_source_alignment.tsv`: CCS labels of the table's aligned sources are
//! rescaled after loading (fingerprints are of the raw corpus), so a checkpoint trained with
//! `ccs_source_alignment_min_shared` is scored against the labels it was trained on. Unset = raw.
//!
//! `score` writes one row per (checkpoint, record, task).
//! RT is reported in the harmonized coordinate (source-native models are mapped with the
//! TRAIN-fit per-source transform). MS2 cosine uses annotated channels 0..4 only.

use anyhow::{Context, Result};
use candle_core::Device;
use redeem_properties::foundation::acquisition_context::{
    apply_acquisition_context, AcquisitionContextTable, FoundationInstrumentContextSpec,
    InstrumentContextVocabulary,
};
use redeem_properties::foundation::ccs_alignment::{rescale_ccs_labels, CcsSourceAlignment};
use redeem_properties::foundation::{
    blind_prediction_record, load_foundation_corpus, FoundationBenchmarkManifest,
    FoundationCorpusConfig, FoundationModel, FoundationPartition,
    FoundationRtHarmonizationTransform, FoundationTrainingRecord, RetentionTimeObjective,
};
use serde::Deserialize;
use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

const EXCLUDED_PREFIX: usize = 2048;
const MS2_CHANNELS: usize = 4;
const MIN_MS2_FRAGMENTS: usize = 6;
const BATCH: usize = 16;

/// Validation (default) or TRAIN. Test (protected TRAIN-HOLDOUT) is not reachable.
fn cohort_partition() -> (FoundationPartition, usize, &'static str) {
    match std::env::var("F2_PARTITION").as_deref() {
        Ok("train") => (FoundationPartition::Train, 0, "train"),
        _ => (
            FoundationPartition::Validation,
            EXCLUDED_PREFIX,
            "validation",
        ),
    }
}

#[derive(Deserialize)]
struct Run {
    corpus: FoundationCorpusConfig,
    benchmark_manifest: PathBuf,
}

/// SplitMix64: small, dependency-free, deterministic.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}

/// Deterministic sample of up to `k` items (partial Fisher-Yates), returned sorted.
fn sample(mut items: Vec<usize>, k: usize, rng: &mut Rng) -> Vec<usize> {
    let k = k.min(items.len());
    for i in 0..k {
        let j = i + (rng.next() % (items.len() - i) as u64) as usize;
        items.swap(i, j);
    }
    items.truncate(k);
    items.sort_unstable();
    items
}

/// Dataset family of a source id: `v4_pxd<digits>` for imported per-run sources (whatever follows),
/// else the id without a trailing `_<rt|ms2|ccs>_<16 hex>` per-run suffix, else the id itself.
fn source_family(source: &str) -> &str {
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

fn family_stratified() -> bool {
    std::env::var("F2_STRATIFY").is_ok_and(|v| v == "family")
}

/// `F2_SKIP_UNLOADABLE=1`: a checkpoint that fails to load is reported as
/// `#checkpoint_load_failed` and skipped instead of aborting the whole run.
fn skip_unloadable() -> bool {
    std::env::var("F2_SKIP_UNLOADABLE").is_ok_and(|v| v == "1")
}

fn remap_instruments() -> bool {
    std::env::var("F2_REMAP_INSTRUMENTS").is_ok_and(|v| v == "1")
}

/// Model instrument id for a corpus instrument name; 0 (unknown) when the model lacks it.
fn model_instrument_id(model_names: &[String], name: Option<&str>) -> u32 {
    // Vocabulary ids are assigned to trimmed names (InstrumentVocabulary::id_for).
    name.map(str::trim)
        .filter(|n| !n.is_empty())
        .and_then(|n| {
            model_names
                .iter()
                .position(|k| k.trim().eq_ignore_ascii_case(n))
        })
        .map_or(0, |i| i as u32)
}

/// What the caller supplies at prediction time (`F2_CONTEXT_ABLATION`, comma separated).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Ablation {
    /// Everything the corpus knows (instrument context and NCE). Rows keep the plain label.
    Full,
    /// Instrument known, NCE not.
    NoNce,
    /// Only the instrument series (e.g. "timsTOF", "Q Exactive") and activation; NCE kept.
    Series,
    /// Only the vendor and activation; NCE kept.
    Vendor,
    /// Peptide and charge only: no instrument, no NCE.
    Unknown,
    /// Full context, resolved as a caller naming it gets it: the checkpoint's `inference_ids`
    /// (for example untrained contexts sent to a trained parent by
    /// `foundation_context_fallback`).
    Fallback,
}

impl Ablation {
    const ALL: [Ablation; 6] = [
        Ablation::Full,
        Ablation::NoNce,
        Ablation::Series,
        Ablation::Vendor,
        Ablation::Unknown,
        Ablation::Fallback,
    ];

    fn name(self) -> &'static str {
        match self {
            Ablation::Full => "full",
            Ablation::NoNce => "no_nce",
            Ablation::Series => "series",
            Ablation::Vendor => "vendor",
            Ablation::Unknown => "unknown",
            Ablation::Fallback => "fallback",
        }
    }

    /// Coarsen/hide `r`'s acquisition context. `r.context.instrument_id` is already the
    /// checkpoint's id. Series/Vendor walk the context's parent chain until the dropped
    /// hierarchy components are unset, exactly as training-time coarsening does.
    fn apply(
        self,
        r: &mut FoundationTrainingRecord,
        spec: Option<&FoundationInstrumentContextSpec>,
    ) {
        let drop: &[&str] = match self {
            Ablation::Full => return,
            Ablation::NoNce => {
                r.context.nce = None;
                return;
            }
            Ablation::Unknown => {
                // What `PredictionInput::unmodified(seq)` + charge sends: no instrument or NCE,
                // and prediction fills the theoretical precursor m/z from peptide and charge.
                *r = blind_prediction_record(r.clone());
                return;
            }
            Ablation::Fallback => {
                let spec = spec.expect("the fallback ablation needs a structured context");
                let id = r.context.instrument_id.unwrap_or(0);
                r.context.instrument_id = Some(spec.inference_id(id));
                return;
            }
            Ablation::Series => &["instrument_model"],
            Ablation::Vendor => &["instrument_model", "series"],
        };
        let spec = spec.expect("series/vendor ablations need a structured context");
        let columns: Vec<usize> = drop
            .iter()
            .filter_map(|d| spec.component_names.iter().position(|c| c == d))
            .collect();
        let mut id = r.context.instrument_id.unwrap_or(0) as usize;
        while id != 0 && columns.iter().any(|&c| spec.components[id][c] != 0) {
            id = spec.parents[id] as usize;
        }
        r.context.instrument_id = Some(id as u32);
    }
}

fn context_ablations() -> Result<Vec<Ablation>> {
    let Ok(value) = std::env::var("F2_CONTEXT_ABLATION") else {
        return Ok(vec![Ablation::Full]);
    };
    value
        .split(',')
        .map(str::trim)
        .filter(|v| !v.is_empty())
        .map(|v| {
            Ablation::ALL
                .into_iter()
                .find(|a| a.name() == v)
                .with_context(|| format!("unknown F2_CONTEXT_ABLATION mode {v:?}"))
        })
        .collect()
}

fn has_rt(r: &FoundationTrainingRecord) -> bool {
    r.retention_time.harmonized.is_some_and(f32::is_finite)
        && r.retention_time.normalized.is_some_and(f32::is_finite)
}
fn has_ccs(r: &FoundationTrainingRecord) -> bool {
    r.ccs.is_some_and(|v| v.is_finite() && v > 0.0) && r.context.charge.is_some()
}
fn ms2_fragments(r: &FoundationTrainingRecord) -> usize {
    r.fragments
        .iter()
        .filter(|f| f.channel < MS2_CHANNELS && f.intensity.is_finite())
        .count()
}
fn has_ms2(r: &FoundationTrainingRecord) -> bool {
    r.context.charge.is_some() && ms2_fragments(r) >= MIN_MS2_FRAGMENTS
}

/// Cosine on annotated fragments (channels 0..4) of one record; None if not computable.
fn ms2_cosine(r: &FoundationTrainingRecord, predicted: &[Vec<f32>]) -> Option<(f64, usize)> {
    let (mut dot, mut pp, mut tt, mut n) = (0.0f64, 0.0f64, 0.0f64, 0usize);
    for f in &r.fragments {
        if f.channel >= MS2_CHANNELS || !f.intensity.is_finite() {
            continue;
        }
        let p = f64::from(*predicted.get(f.cleavage_index)?.get(f.channel)?);
        if !p.is_finite() {
            return None;
        }
        let t = f64::from(f.intensity);
        dot += p * t;
        pp += p * p;
        tt += t * t;
        n += 1;
    }
    let d = (pp + 1e-8).sqrt() * (tt + 1e-8).sqrt();
    (n > 0 && d > 0.0).then(|| ((dot / d).clamp(-1.0, 1.0), n))
}

fn to_harmonized(
    objective: RetentionTimeObjective,
    p: f32,
    t: &FoundationRtHarmonizationTransform,
) -> Option<f64> {
    match objective {
        RetentionTimeObjective::Harmonized => Some(f64::from(p)),
        RetentionTimeObjective::Normalized | RetentionTimeObjective::IntrinsicAndObserved => {
            t.harmonize(p).map(f64::from)
        }
        RetentionTimeObjective::Observed => None,
    }
}

fn sha256_file(path: &str) -> Result<String> {
    let out = std::process::Command::new("sha256sum").arg(path).output()?;
    anyhow::ensure!(out.status.success(), "sha256sum failed for {path}");
    Ok(String::from_utf8(out.stdout)?
        .split_whitespace()
        .next()
        .unwrap_or_default()
        .to_string())
}

struct Loaded {
    corpus: redeem_properties::foundation::FoundationCorpus,
    benchmark: FoundationBenchmarkManifest,
    transforms: BTreeMap<String, FoundationRtHarmonizationTransform>,
    acquisition: Option<Acquisition>,
}

struct Acquisition {
    vocabulary: InstrumentContextVocabulary,
    table: AcquisitionContextTable,
    fill_missing_nce: bool,
}

fn load_acquisition(run: &Run) -> Result<Option<Acquisition>> {
    let (vocabulary, table, fill_missing_nce) = match (
        &run.corpus.acquisition_context,
        std::env::var("F2_ACQ_CONTEXT"),
    ) {
        (Some(ac), _) => (ac.vocabulary.clone(), ac.table.clone(), ac.fill_missing_nce),
        (None, Ok(dir)) => {
            let dir = PathBuf::from(dir);
            (
                dir.join("instrument_context_vocab.tsv"),
                dir.join("acquisition_context.tsv"),
                true,
            )
        }
        (None, Err(_)) => return Ok(None),
    };
    let vocabulary = InstrumentContextVocabulary::from_tsv(&vocabulary)?;
    let table = AcquisitionContextTable::from_tsv(&table, &vocabulary)?;
    println!(
        "#acquisition_context	contexts={}	table_keys={}",
        vocabulary.keys().len(),
        table.len()
    );
    Ok(Some(Acquisition {
        vocabulary,
        table,
        fill_missing_nce,
    }))
}

/// Corpus record `i` with its structured acquisition context applied (as in training).
fn with_acquisition_context(l: &Loaded, i: usize) -> Option<FoundationTrainingRecord> {
    let acq = l.acquisition.as_ref()?;
    let source = &l.corpus.sources[l.corpus.provenance[i].source_index];
    let mut record = [l.corpus.records[i].clone()];
    apply_acquisition_context(
        &mut record,
        &source.id,
        &source.path,
        &acq.table,
        &acq.vocabulary,
        acq.fill_missing_nce,
    );
    let [record] = record;
    Some(record)
}

fn load(args: &[String]) -> Result<Loaded> {
    let observed = sha256_file(&args[0])?;
    anyhow::ensure!(args[1] == observed, "run YAML SHA256 mismatch: {observed}");
    let run: Run = serde_yaml::from_str(&std::fs::read_to_string(&args[0])?)?;
    let transforms = run
        .corpus
        .sources
        .iter()
        .filter_map(|s| s.rt_harmonization.clone().map(|t| (s.id.clone(), t)))
        .collect();
    let acquisition = load_acquisition(&run)?;
    let mut corpus = load_foundation_corpus(&run.corpus)?;
    let benchmark = FoundationBenchmarkManifest::read_tsv(&run.benchmark_manifest)?;
    benchmark.validate_against_records(&corpus.records)?;
    let c = format!("fnv1a64:{:016x}", corpus.corpus_fingerprint);
    let b = format!("fnv1a64:{:016x}", benchmark.manifest_fingerprint());
    anyhow::ensure!(c == args[2], "corpus fingerprint {c}");
    anyhow::ensure!(b == args[3], "benchmark fingerprint {b}");
    println!("#run_yaml_sha256\t{observed}\n#corpus_fingerprint\t{c}\n#benchmark_fingerprint\t{b}\n#test_labels_read\tLOADED_NOT_SCORED");
    if let Ok(path) = std::env::var("F2_CCS_ALIGNMENT") {
        // Score CCS against the aligned labels a `ccs_source_alignment_min_shared` run trained on.
        let scales = CcsSourceAlignment::read_scales_tsv(&std::fs::read_to_string(&path)?)
            .with_context(|| format!("read F2_CCS_ALIGNMENT {path}"))?;
        let rescaled = rescale_ccs_labels(&mut corpus.records, &corpus.provenance, &scales);
        println!(
            "#ccs_alignment\t{path}\tsources={}\trescaled={rescaled}",
            scales.len()
        );
    }
    Ok(Loaded {
        corpus,
        benchmark,
        transforms,
        acquisition,
    })
}

fn select(args: &[String]) -> Result<()> {
    anyhow::ensure!(
        args.len() == 6,
        "select needs RUN SHA CORPUS BENCH SEED PER_TASK"
    );
    let l = load(args)?;
    let seed: u64 = args[4].parse().context("SEED")?;
    let per_task: usize = args[5].parse().context("PER_TASK")?;
    let (partition, prefix, partition_name) = cohort_partition();
    let validation = l.benchmark.partition_indices(partition);
    anyhow::ensure!(validation.len() > prefix, "partition too small");
    // pool[source][task] -> record indices
    let mut pool: BTreeMap<String, [Vec<usize>; 3]> = BTreeMap::new();
    for &i in &validation[prefix..] {
        let r = &l.corpus.records[i];
        let source = l.corpus.provenance[i].source_id.clone();
        let stratum = if family_stratified() {
            source_family(&source).to_string()
        } else {
            source.clone()
        };
        let entry = pool.entry(stratum).or_default();
        if has_rt(r) && l.transforms.contains_key(&source) {
            entry[0].push(i);
        }
        if has_ccs(r) {
            entry[1].push(i);
        }
        if has_ms2(r) {
            entry[2].push(i);
        }
    }
    if partition_name == "validation" {
        println!(
            "#seed\t{seed}\n#per_task\t{per_task}\n#excluded_validation_prefix\t{EXCLUDED_PREFIX}"
        );
    } else {
        println!("#seed\t{seed}\n#per_task\t{per_task}\n#partition\t{partition_name}");
    }
    if family_stratified() {
        println!("#stratify\tfamily");
    }
    println!("#pool\tsource\trt\tccs\tms2");
    for (s, p) in &pool {
        println!("#pool\t{s}\t{}\t{}\t{}", p[0].len(), p[1].len(), p[2].len());
    }
    println!("task\tsource\tcorpus_record_index");
    for (s, p) in &pool {
        // Independent stream per (source, task) so adding a source never changes others.
        for (t, name) in ["rt", "ccs", "ms2"].iter().enumerate() {
            let mut h = seed ^ (t as u64 + 1).wrapping_mul(0x9e37_79b9);
            for b in s.bytes() {
                h = (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
            }
            for i in sample(p[t].clone(), per_task, &mut Rng(h)) {
                println!("{name}\t{}\t{i}", l.corpus.provenance[i].source_id);
            }
        }
    }
    println!("#F2_SCORECARD_SELECT=COMPLETE");
    Ok(())
}

/// Parse and validate a cohort file: every record must be in the scored partition, match its
/// source and carry the task prerequisites. Returns task -> record indices in file order.
fn read_cohort(l: &Loaded, path: &str) -> Result<BTreeMap<&'static str, Vec<usize>>> {
    let (partition, prefix, partition_name) = cohort_partition();
    if partition_name != "validation" {
        println!("#partition\t{partition_name}");
    }
    let validation: BTreeSet<usize> = l
        .benchmark
        .partition_indices(partition)
        .into_iter()
        .skip(prefix)
        .collect();
    let mut tasks: BTreeMap<&'static str, Vec<usize>> = BTreeMap::new();
    let text = std::fs::read_to_string(path)?;
    for line in text
        .lines()
        .filter(|l| !l.starts_with('#') && !l.starts_with("task\t"))
    {
        let f: Vec<&str> = line.split('\t').collect();
        anyhow::ensure!(f.len() == 3, "bad cohort row {line}");
        let i: usize = f[2].parse()?;
        anyhow::ensure!(
            validation.contains(&i),
            "cohort record {i} is not in partition {partition_name}"
        );
        anyhow::ensure!(
            l.corpus.provenance[i].source_id == f[1],
            "source mismatch for {i}"
        );
        let task = match f[0] {
            "rt" => "rt",
            "ccs" => "ccs",
            "ms2" => "ms2",
            other => anyhow::bail!("unknown task {other}"),
        };
        let r = &l.corpus.records[i];
        let eligible = match task {
            "rt" => has_rt(r) && l.transforms.contains_key(f[1]),
            "ccs" => has_ccs(r),
            _ => has_ms2(r),
        };
        anyhow::ensure!(
            eligible,
            "cohort record {i} lacks {task} prerequisites (label/transform)"
        );
        tasks.entry(task).or_default().push(i);
    }
    Ok(tasks)
}

fn score(args: &[String]) -> Result<()> {
    anyhow::ensure!(
        args.len() >= 6,
        "score needs RUN SHA CORPUS BENCH COHORT LABEL=CKPT..."
    );
    let l = load(args)?;
    let cohort_sha = sha256_file(&args[4])?;
    println!("#cohort_sha256\t{cohort_sha}");
    let tasks = read_cohort(&l, &args[4])?;
    if let Ok(path) = std::env::var("F2_META_OUT") {
        let mut f = std::io::BufWriter::new(std::fs::File::create(&path)?);
        write_meta(&l, &tasks, &mut f)?;
        std::io::Write::flush(&mut f)?;
    }
    println!("label\ttask\tsource\tcorpus_record_index\ttarget\tprediction\tn_fragments");
    let ablations = context_ablations()?;
    for spec in &args[5..] {
        let (label, ckpt) = spec.split_once('=').context("LABEL=CKPT expected")?;
        let (model, objective) = {
            let load_start = std::time::Instant::now();
            let m = match FoundationModel::load(ckpt, Device::Cpu) {
                Ok(m) => m,
                Err(e) if skip_unloadable() => {
                    let msg = format!("{e:#}").replace(['\t', '\n'], " ");
                    println!("#checkpoint_load_failed\t{label}\t{ckpt}\t{msg}");
                    continue;
                }
                Err(e) => return Err(e),
            };
            let o = m.config().rt_objective;
            if timing_enabled() {
                eprintln!(
                    "#timing\t{label}\tload_seconds\t{:.6}",
                    load_start.elapsed().as_secs_f64()
                );
            }
            (m, o)
        };
        println!("#checkpoint\t{label}\t{ckpt}\t{objective:?}");
        // Structured-context checkpoints read context keys; free-text ones keep corpus labels.
        let use_context = model.config().peptide.instrument_context.is_some();
        // `unknown` clears everything the acquisition table supplies, so only other modes need it.
        let needs_acquisition = use_context && ablations.iter().any(|&m| m != Ablation::Unknown);
        anyhow::ensure!(
            !needs_acquisition || l.acquisition.is_some(),
            "{label} was trained with structured acquisition context: set F2_ACQ_CONTEXT or corpus.acquisition_context"
        );
        if use_context {
            println!(
                "#instrument_context\t{label}\tcontexts={}",
                model.instrument_names().len()
            );
        }
        // Corpus instrument id -> this checkpoint's id (by name), when remapping is enabled.
        let instrument_map: Option<Vec<u32>> = remap_instruments().then(|| {
            l.corpus
                .instrument_names
                .iter()
                .map(|n| model_instrument_id(model.instrument_names(), Some(n)))
                .collect()
        });
        if let Some(map) = &instrument_map {
            let known = map.iter().filter(|&&id| id != 0).count();
            println!(
                "#instrument_remap\t{label}\tcorpus_names={}\tknown_to_model={known}",
                map.len()
            );
        }
        let mut predict_seconds = 0.0f64;
        let mut predicted_records = 0usize;
        let spec = model.config().peptide.instrument_context.as_ref();
        for &mode in &ablations {
            if matches!(
                mode,
                Ablation::Series | Ablation::Vendor | Ablation::Fallback
            ) && spec.is_none()
            {
                println!(
                    "#ablation_skipped\t{label}\t{}\tno structured instrument context",
                    mode.name()
                );
                continue;
            }
            let row_label = match mode {
                Ablation::Full => label.to_string(),
                other => format!("{label}@{}", other.name()),
            };
            for (task, indices) in &tasks {
                for chunk in indices.chunks(BATCH) {
                    let mut records: Vec<_> = chunk
                        .iter()
                        .map(|&i| match use_context {
                            // Absent only for `unknown`-only runs (guarded above).
                            true => with_acquisition_context(&l, i)
                                .unwrap_or_else(|| l.corpus.records[i].clone()),
                            false => l.corpus.records[i].clone(),
                        })
                        .collect();
                    if use_context {
                        // The exact context key the record was trained with. Not
                        // `instrument_id_for_name`: its inference alias maps a bare key with
                        // unknown activation to the default-activation (e.g. HCD) context.
                        for r in &mut records {
                            r.context.instrument_id = Some(model_instrument_id(
                                model.instrument_names(),
                                r.context.instrument_name.as_deref(),
                            ));
                        }
                    } else if instrument_map.is_some() {
                        for r in &mut records {
                            r.context.instrument_id = Some(model_instrument_id(
                                model.instrument_names(),
                                r.context.instrument_name.as_deref(),
                            ));
                        }
                    }
                    for r in &mut records {
                        mode.apply(r, spec);
                    }
                    let predict_start = std::time::Instant::now();
                    // (rt, ccs, ms2) per record
                    let preds: Vec<(Option<f32>, Option<f32>, Option<Vec<Vec<f32>>>)> = model
                        .predict_records(&records)?
                        .into_iter()
                        .map(|p| (p.rt, p.ccs, p.ms2))
                        .collect();
                    predict_seconds += predict_start.elapsed().as_secs_f64();
                    predicted_records += records.len();
                    for ((&i, r), (rt, ccs, ms2)) in chunk.iter().zip(&records).zip(preds) {
                        let source = &l.corpus.provenance[i].source_id;
                        let (target, prediction, n) = match *task {
                            "rt" => (
                                f64::from(r.retention_time.harmonized.unwrap()),
                                rt.and_then(|p| to_harmonized(objective, p, &l.transforms[source])),
                                1,
                            ),
                            "ccs" => (f64::from(r.ccs.unwrap()), ccs.map(f64::from), 1),
                            _ => match ms2.as_deref().and_then(|p| ms2_cosine(r, p)) {
                                Some((c, n)) => (1.0, Some(c), n),
                                None => (1.0, None, 0),
                            },
                        };
                        let p = prediction.map_or("NA".to_string(), |v| format!("{v:.6}"));
                        println!("{row_label}\t{task}\t{source}\t{i}\t{target:.6}\t{p}\t{n}");
                    }
                }
            }
        }
        if timing_enabled() {
            eprintln!(
                "#timing\t{label}\tpredict_seconds\t{predict_seconds:.6}\trecords\t{predicted_records}\tms_per_record\t{:.4}",
                1000.0 * predict_seconds / predicted_records.max(1) as f64
            );
        }
    }
    println!("#F2_SCORECARD_SCORE=COMPLETE");
    Ok(())
}

/// Opt-in warm-inference timing on stderr (`F2_TIMING=1`). Scores on stdout are unchanged.
fn timing_enabled() -> bool {
    std::env::var("F2_TIMING").is_ok_and(|v| v == "1")
}

/// Observed labels of every cohort (task, record), exactly as `score` compares them, so external
/// predictors can be scored on the same cohort: harmonized RT (minutes), CCS, and the annotated
/// MS2 fragments of channels 0..4 as `cleavage:channel:intensity` (`;`-separated).
fn targets(args: &[String]) -> Result<()> {
    anyhow::ensure!(args.len() == 5, "targets needs RUN SHA CORPUS BENCH COHORT");
    let l = load(args)?;
    let tasks = read_cohort(&l, &args[4])?;
    let mut out = std::io::BufWriter::new(std::io::stdout().lock());
    use std::io::Write;
    writeln!(out, "task\tsource\tcorpus_record_index\ttarget\tfragments")?;
    for (task, records) in &tasks {
        for &i in records {
            let r = &l.corpus.records[i];
            let source = &l.corpus.provenance[i].source_id;
            let (target, fragments) = match *task {
                "rt" => (r.retention_time.harmonized.map(f64::from), String::new()),
                "ccs" => (r.ccs.map(f64::from), String::new()),
                _ => {
                    let f: Vec<String> = r
                        .fragments
                        .iter()
                        .filter(|f| f.channel < MS2_CHANNELS && f.intensity.is_finite())
                        .map(|f| format!("{}:{}:{}", f.cleavage_index, f.channel, f.intensity))
                        .collect();
                    (None, f.join(";"))
                }
            };
            let t = target.map_or("NA".to_string(), |v| format!("{v}"));
            writeln!(out, "{task}\t{source}\t{i}\t{t}\t{fragments}")?;
        }
    }
    writeln!(out, "#F2_SCORECARD_TARGETS=COMPLETE")?;
    // BufWriter ignores flush errors on drop; surface a truncated export as a failure.
    out.flush()?;
    Ok(())
}

/// Per-record context for every cohort record (one row per record, not per task).
fn meta(args: &[String]) -> Result<()> {
    anyhow::ensure!(args.len() == 5, "meta needs RUN SHA CORPUS BENCH COHORT");
    let l = load(args)?;
    let tasks = read_cohort(&l, &args[4])?;
    write_meta(&l, &tasks, &mut std::io::stdout().lock())
}

fn write_meta(
    l: &Loaded,
    tasks: &BTreeMap<&'static str, Vec<usize>>,
    out: &mut impl std::io::Write,
) -> Result<()> {
    let records: BTreeSet<usize> = tasks.values().flatten().copied().collect();
    writeln!(out, "corpus_record_index\tsource\tsequence\tlength\tmodifications\tn_mods\tcharge\tnce\tinstrument\tprecursor_mz\tcontext_key\tcontext_nce")?;
    let opt = |v: Option<String>| v.unwrap_or_else(|| "NA".to_string());
    for i in records {
        let r = &l.corpus.records[i];
        let ctx = with_acquisition_context(l, i);
        let mods: Vec<String> = r
            .peptidoform
            .modifications
            .iter()
            .map(|m| {
                let site = match m.site {
                    redeem_properties::foundation::FoundationModificationSite::Residue(k) => {
                        let aa = r
                            .peptidoform
                            .sequence
                            .as_bytes()
                            .get(k)
                            .map_or('?', |&b| b as char);
                        format!("{aa}{}", k + 1)
                    }
                    redeem_properties::foundation::FoundationModificationSite::NTerm => {
                        "Nterm".to_string()
                    }
                    redeem_properties::foundation::FoundationModificationSite::CTerm => {
                        "Cterm".to_string()
                    }
                };
                match m.unimod_id {
                    Some(u) => format!("{site}:UniMod:{u}"),
                    None => format!("{site}:{:+.4}", m.mass_delta),
                }
            })
            .collect();
        writeln!(
            out,
            "{i}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            l.corpus.provenance[i].source_id,
            r.peptidoform.sequence,
            r.peptidoform.sequence.len(),
            if mods.is_empty() {
                "-".to_string()
            } else {
                mods.join(";")
            },
            mods.len(),
            opt(r.context.charge.map(|v| v.to_string())),
            opt(r.context.nce.map(|v| format!("{v:.2}"))),
            opt(r.context.instrument_name.clone()),
            opt(r.context.precursor_mz.map(|v| format!("{v:.5}"))),
            opt(ctx.as_ref().and_then(|c| c.context.instrument_name.clone())),
            opt(ctx
                .as_ref()
                .and_then(|c| c.context.nce)
                .map(|v| format!("{v:.2}"))),
        )?;
    }
    writeln!(out, "#F2_SCORECARD_META=COMPLETE")?;
    Ok(())
}

fn self_test() {
    assert_eq!(
        source_family("v4_pxd030983_rt_0123456789abcdef"),
        "v4_pxd030983"
    );
    assert_eq!(
        source_family("v4_pxd004732_ms2_5f0f5d6fe376fe27"),
        "v4_pxd004732"
    );
    assert_eq!(source_family("pxd058337_15spd_gpf"), "pxd058337_15spd_gpf");
    assert_eq!(source_family("x_rt_short"), "x_rt_short");
    assert_eq!(
        source_family(
            "v4_pxd004732_rt_maxquant_1_5_3_30_maxquant_evidence_native_00212c91795bbbf3"
        ),
        "v4_pxd004732"
    );
    assert_eq!(source_family("y_ms2_0123456789abcdef"), "y");
    let names = vec!["unknown".to_string(), "Q Exactive".to_string()];
    assert_eq!(model_instrument_id(&names, Some("q exactive")), 1);
    assert_eq!(model_instrument_id(&names, Some("Orbitrap Astral")), 0);
    assert_eq!(model_instrument_id(&names, None), 0);
    assert_eq!(model_instrument_id(&names, Some(" Q Exactive ")), 1);
    assert_eq!(model_instrument_id(&names, Some("  ")), 0);
    let a = sample((0..100).collect(), 10, &mut Rng(7));
    let b = sample((0..100).collect(), 10, &mut Rng(7));
    assert_eq!(a, b);
    assert_eq!(a.len(), 10);
    assert!(a.windows(2).all(|w| w[0] < w[1]));
    assert_eq!(sample((0..3).collect(), 10, &mut Rng(1)), vec![0, 1, 2]);
    let t = FoundationRtHarmonizationTransform {
        scale: 0.5,
        offset: 30.0,
        calibration_id: "t".into(),
    };
    assert_eq!(
        to_harmonized(RetentionTimeObjective::IntrinsicAndObserved, 40.0, &t),
        Some(50.0)
    );
    assert_eq!(
        to_harmonized(RetentionTimeObjective::Harmonized, 40.0, &t),
        Some(40.0)
    );
    let saved = std::env::var("F2_PARTITION").ok();
    for (value, expected) in [
        (Some("train"), FoundationPartition::Train),
        (Some("test"), FoundationPartition::Validation),
        (Some("Test"), FoundationPartition::Validation),
        (None, FoundationPartition::Validation),
    ] {
        match value {
            Some(v) => std::env::set_var("F2_PARTITION", v),
            None => std::env::remove_var("F2_PARTITION"),
        }
        assert_eq!(cohort_partition().0, expected, "{value:?}");
    }
    match saved {
        Some(v) => std::env::set_var("F2_PARTITION", v),
        None => std::env::remove_var("F2_PARTITION"),
    }
    // unknown <- unknown|hcd <- vendor:thermo|hcd <- series:q_exactive|hcd <- Q Exactive HF|hcd
    let spec = FoundationInstrumentContextSpec {
        component_names: vec![
            "instrument_model".into(),
            "series".into(),
            "vendor".into(),
            "activation".into(),
        ],
        component_cardinalities: vec![2, 2, 2, 2],
        components: vec![
            vec![0, 0, 0, 0],
            vec![0, 0, 0, 1],
            vec![0, 0, 1, 1],
            vec![0, 1, 1, 1],
            vec![1, 1, 1, 1],
        ],
        parents: vec![0, 0, 1, 2, 3],
        inference_ids: Vec::new(),
    };
    let mut base = FoundationTrainingRecord {
        peptidoform: redeem_properties::foundation::PeptidoformInput::unmodified("PEPTIDEK"),
        retention_time: Default::default(),
        ccs: None,
        fragments: Vec::new(),
        observed_spectrum_peaks: Vec::new(),
        context: Default::default(),
        run_id: None,
    };
    base.context.instrument_id = Some(4);
    base.context.nce = Some(27.0);
    base.context.precursor_mz = Some(465.2);
    base.context.charge = Some(2);
    let ablated = |mode: Ablation| {
        let mut r = base.clone();
        mode.apply(&mut r, Some(&spec));
        (r.context.instrument_id, r.context.nce)
    };
    assert_eq!(ablated(Ablation::Full), (Some(4), Some(27.0)));
    assert_eq!(ablated(Ablation::NoNce), (Some(4), None));
    assert_eq!(ablated(Ablation::Series), (Some(3), Some(27.0)));
    assert_eq!(ablated(Ablation::Vendor), (Some(2), Some(27.0)));
    assert_eq!(ablated(Ablation::Unknown), (Some(0), None));
    // Identity inference ids keep the context; a fallback alias redirects it, NCE kept.
    assert_eq!(ablated(Ablation::Fallback), (Some(4), Some(27.0)));
    let mut aliased = spec.clone();
    aliased.inference_ids = vec![0, 1, 2, 3, 3];
    let mut r = base.clone();
    Ablation::Fallback.apply(&mut r, Some(&aliased));
    assert_eq!(
        (r.context.instrument_id, r.context.nce),
        (Some(3), Some(27.0))
    );
    let mut unknown = base.clone();
    Ablation::Unknown.apply(&mut unknown, Some(&spec));
    // Theoretical [M+2H]2+ of PEPTIDEK (neutral 927.4549 Da) replaces the measured 465.2.
    let mz = unknown.context.precursor_mz.expect("theoretical m/z");
    assert!((mz - 464.7347).abs() < 1e-3, "{mz}");
    assert_eq!(unknown.context.charge, Some(2));
    let mut no_nce = base.clone();
    Ablation::NoNce.apply(&mut no_nce, Some(&spec));
    assert_eq!(no_nce.context.precursor_mz, Some(465.2));
    // Context keys resolve exactly; no inference alias (bare model -> default activation).
    let keys = vec![
        "unknown".to_string(),
        "Orbitrap Fusion Lumos".to_string(),
        "Orbitrap Fusion Lumos|hcd".to_string(),
    ];
    assert_eq!(model_instrument_id(&keys, Some("Orbitrap Fusion Lumos")), 1);
    std::env::set_var("F2_CONTEXT_ABLATION", "full, unknown,no_nce");
    assert_eq!(
        context_ablations().unwrap(),
        [Ablation::Full, Ablation::Unknown, Ablation::NoNce]
    );
    std::env::set_var("F2_CONTEXT_ABLATION", "blind");
    assert!(context_ablations().is_err());
    std::env::remove_var("F2_CONTEXT_ABLATION");
    assert_eq!(context_ablations().unwrap(), [Ablation::Full]);
    println!("F2_SCORECARD_SELF_TEST=PASS");
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("--self-test") => {
            self_test();
            Ok(())
        }
        Some("select") => select(&args[1..]),
        Some("score") => score(&args[1..]),
        Some("meta") => meta(&args[1..]),
        Some("targets") => targets(&args[1..]),
        _ => anyhow::bail!(
            "usage: foundation_f2_scorecard select|score|meta|targets|--self-test ..."
        ),
    }
}
