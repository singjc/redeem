//! Embedding probe: does the foundation model separate records by instrument?
//!
//! For a fixed cohort (the `task\tsource\tcorpus_record_index` file written by
//! `foundation_f2_scorecard select`) and each checkpoint, writes to `OUT_DIR/<label>_*`:
//!
//! - `rows.tsv`: one row per unique cohort record (source, PRIDE accession, instrument, model instrument id,
//!   charge, NCE, length, modification count, cohort tasks).
//! - `{natural,unknown}_{peptide,rt,ccs,ms2}.f32`: row-major little-endian `f32` matrices
//!   (`n_rows x dim`, dims in `dims.tsv`). `natural` uses the record's instrument (mapped to the
//!   checkpoint vocabulary by name, unknown names -> 0); `unknown` forces instrument id 0;
//!   `blind` sends only the peptide and charge (instrument 0, no NCE, no precursor m/z), what a
//!   caller without acquisition metadata sends.
//!   Comparing the two separates "the instrument token changes the embedding" from "datasets on
//!   different instruments contain different peptides".
//! - `swap.tsv`: for SWAP_N evenly spaced cohort records of each task, predictions and embedding
//!   cosines with every instrument id of the checkpoint vocabulary (structured-context
//!   checkpoints: id 0 plus every context used by the cohort; `SWAP_ALL=1` for all): RT, CCS, MS2 cosine against
//!   the observed spectrum, MS2 cosine against the natural-instrument prediction, and cosine of the
//!   peptide/MS2-token embeddings against the natural-instrument embeddings.
//! - `instrument_tables.tsv`: every learned instrument embedding row.
//!
//! usage: foundation_embed RUN.yaml COHORT.tsv OUT_DIR SWAP_N LABEL=CKPT...
//! Device: CUDA 0 when available (`EMBED_CPU=1` forces CPU).

use anyhow::{Context, Result};
use candle_core::Device;
use redeem_properties::foundation::acquisition_context::pride_accession;
use redeem_properties::foundation::{
    load_foundation_corpus, FoundationCorpusConfig, FoundationModel, FoundationTrainingRecord,
};
use serde::Deserialize;
use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::path::{Path, PathBuf};

const BATCH: usize = 32;
const MS2_CHANNELS: usize = 4;

#[derive(Deserialize)]
struct Run {
    corpus: FoundationCorpusConfig,
}

fn model_instrument_id(model_names: &[String], name: Option<&str>) -> u32 {
    name.and_then(|n| {
        let n = n.trim().to_ascii_lowercase();
        model_names
            .iter()
            .position(|m| m.trim().to_ascii_lowercase() == n)
    })
    .map_or(0, |i| i as u32)
}

fn ms2_cosine(r: &FoundationTrainingRecord, predicted: &[Vec<f32>]) -> Option<f64> {
    let (mut dot, mut pp, mut tt, mut n) = (0.0f64, 0.0f64, 0.0f64, 0usize);
    for f in &r.fragments {
        if f.channel >= MS2_CHANNELS || !f.intensity.is_finite() {
            continue;
        }
        let p = f64::from(*predicted.get(f.cleavage_index)?.get(f.channel)?);
        let t = f64::from(f.intensity);
        dot += p * t;
        pp += p * p;
        tt += t * t;
        n += 1;
    }
    let d = (pp + 1e-8).sqrt() * (tt + 1e-8).sqrt();
    (n > 0 && d > 0.0).then(|| (dot / d).clamp(-1.0, 1.0))
}

/// Cosine between two predicted MS2 matrices over annotated channels 0..4.
fn matrix_cosine(a: &[Vec<f32>], b: &[Vec<f32>]) -> f64 {
    let (mut dot, mut aa, mut bb) = (0.0f64, 0.0f64, 0.0f64);
    for (ra, rb) in a.iter().zip(b) {
        for (x, y) in ra.iter().zip(rb).take(MS2_CHANNELS) {
            let (x, y) = (f64::from(*x), f64::from(*y));
            dot += x * y;
            aa += x * x;
            bb += y * y;
        }
    }
    dot / ((aa * bb).sqrt() + 1e-12)
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let (mut dot, mut aa, mut bb) = (0.0f64, 0.0f64, 0.0f64);
    for (x, y) in a.iter().zip(b) {
        let (x, y) = (f64::from(*x), f64::from(*y));
        dot += x * y;
        aa += x * x;
        bb += y * y;
    }
    dot / ((aa * bb).sqrt() + 1e-12)
}

fn opt<T: std::fmt::Display>(v: Option<T>) -> String {
    v.map_or("NA".to_string(), |v| v.to_string())
}

fn clean(s: &str) -> String {
    s.replace(['\t', '\n'], " ")
}

/// Embeddings for records under a fixed instrument assignment.
struct Embedded {
    kinds: Vec<(&'static str, Vec<Vec<f32>>)>,
}

fn embed(model: &FoundationModel, records: &[FoundationTrainingRecord]) -> Result<Embedded> {
    let mut peptide = Vec::with_capacity(records.len());
    let mut tasks: [Vec<Vec<f32>>; 3] = Default::default();
    for chunk in records.chunks(BATCH) {
        let e = model.record_embeddings(chunk)?;
        peptide.extend(e.peptide);
        if let Some([rt, ccs, ms2]) = e.task_tokens {
            tasks[0].extend(rt);
            tasks[1].extend(ccs);
            tasks[2].extend(ms2);
        }
    }
    let mut kinds = vec![("peptide", peptide)];
    let [rt, ccs, ms2] = tasks;
    for (name, m) in [("rt", rt), ("ccs", ccs), ("ms2", ms2)] {
        if !m.is_empty() {
            kinds.push((name, m));
        }
    }
    Ok(Embedded { kinds })
}

fn predict(
    model: &FoundationModel,
    records: &[FoundationTrainingRecord],
) -> Result<Vec<redeem_properties::models::model_interface::PredictionOutput>> {
    let mut out = Vec::with_capacity(records.len());
    for chunk in records.chunks(BATCH) {
        out.extend(model.predict_records(chunk)?);
    }
    Ok(out)
}

fn write_matrix(path: &Path, m: &[Vec<f32>]) -> Result<()> {
    let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
    for row in m {
        for v in row {
            f.write_all(&v.to_le_bytes())?;
        }
    }
    f.flush()?;
    Ok(())
}

/// Peptide and charge only: instrument 0, no NCE, no precursor m/z.
fn blind(records: &[FoundationTrainingRecord]) -> Vec<FoundationTrainingRecord> {
    records
        .iter()
        .map(|r| {
            let mut r = r.clone();
            r.context.instrument_id = Some(0);
            r.context.instrument_name = None;
            r.context.nce = None;
            r.context.precursor_mz = None;
            r
        })
        .collect()
}

fn with_instrument(records: &[FoundationTrainingRecord], id: u32) -> Vec<FoundationTrainingRecord> {
    records
        .iter()
        .map(|r| {
            let mut r = r.clone();
            r.context.instrument_id = Some(id);
            r
        })
        .collect()
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    anyhow::ensure!(
        args.len() >= 5,
        "usage: foundation_embed RUN.yaml COHORT.tsv OUT_DIR SWAP_N LABEL=CKPT..."
    );
    let run: Run = serde_yaml::from_str(&std::fs::read_to_string(&args[0])?)?;
    let out = PathBuf::from(&args[2]);
    std::fs::create_dir_all(&out)?;
    let swap_n: usize = args[3].parse().context("SWAP_N")?;

    // Cohort: unique record indices in file order, with the tasks each was selected for.
    let mut order: Vec<usize> = Vec::new();
    let mut tasks: BTreeMap<usize, BTreeSet<String>> = BTreeMap::new();
    let mut by_task: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for line in std::fs::read_to_string(&args[1])?
        .lines()
        .filter(|l| !l.starts_with('#') && !l.starts_with("task\t"))
    {
        let f: Vec<&str> = line.split('\t').collect();
        anyhow::ensure!(f.len() == 3, "bad cohort row {line}");
        let i: usize = f[2].parse()?;
        if !tasks.contains_key(&i) {
            order.push(i);
        }
        tasks.entry(i).or_default().insert(f[0].to_string());
        by_task.entry(f[0].to_string()).or_default().push(i);
    }
    eprintln!("cohort records={} tasks={:?}", order.len(), by_task.keys());

    let mut corpus = load_foundation_corpus(&run.corpus)?;
    // Source-native cohort records for free-text checkpoints; with `corpus.acquisition_context`,
    // a second copy carries the structured context keys and sidecar NCE used in training.
    let raw_cohort: Vec<FoundationTrainingRecord> =
        order.iter().map(|&i| corpus.records[i].clone()).collect();
    let context_cohort: Option<Vec<FoundationTrainingRecord>> = corpus
        .apply_acquisition_context()
        .map(|_| order.iter().map(|&i| corpus.records[i].clone()).collect());
    let device = if std::env::var("EMBED_CPU").is_ok_and(|v| v == "1") {
        Device::Cpu
    } else {
        Device::cuda_if_available(0)?
    };
    eprintln!(
        "corpus loaded records={} device={device:?}",
        corpus.records.len()
    );
    let position: BTreeMap<usize, usize> = order.iter().enumerate().map(|(p, &i)| (i, p)).collect();
    // PRIDE accession per cohort record, matched as `training.holdout_accessions` matches.
    let accession: BTreeMap<usize, String> = corpus
        .sources
        .iter()
        .flat_map(|source| {
            let a = pride_accession(&format!("{} {}", source.id, source.path.display()))
                .unwrap_or_else(|| "NA".into());
            (source.record_start..source.record_start + source.record_count)
                .filter(|i| position.contains_key(i))
                .map(move |i| (i, a.clone()))
        })
        .collect();

    for spec in &args[4..] {
        let (label, ckpt) = spec.split_once('=').context("LABEL=CKPT expected")?;
        let start = std::time::Instant::now();
        let model = FoundationModel::load(ckpt, device.clone())?;
        let names = model.instrument_names().to_vec();
        let structured = model.config().peptide.instrument_context.is_some();
        let cohort = match (structured, &context_cohort) {
            (false, _) => &raw_cohort,
            (true, Some(records)) => records,
            (true, None) => anyhow::bail!(
                "{label} uses structured acquisition context: the run YAML needs corpus.acquisition_context"
            ),
        };
        let natural: Vec<FoundationTrainingRecord> = cohort
            .iter()
            .map(|r| {
                let mut r = r.clone();
                // Exact vocabulary position for both kinds of checkpoint. Not
                // `instrument_id_for_name`: its inference alias would map a context key trained
                // with unknown activation to the model's default-activation context.
                r.context.instrument_id = Some(model_instrument_id(
                    &names,
                    r.context.instrument_name.as_deref(),
                ));
                r
            })
            .collect();

        let mut rows = std::io::BufWriter::new(std::fs::File::create(
            out.join(format!("{label}_rows.tsv")),
        )?);
        writeln!(rows, "row\tcorpus_record_index\tsource\taccession\tinstrument\tmodel_instrument_id\tmodel_instrument\tcharge\tnce\tlength\tn_mods\ttasks")?;
        for (p, (&i, r)) in order.iter().zip(&natural).enumerate() {
            let id = r.context.instrument_id.unwrap_or(0) as usize;
            writeln!(
                rows,
                "{p}\t{i}\t{}\t{}\t{}\t{id}\t{}\t{}\t{}\t{}\t{}\t{}",
                corpus.provenance[i].source_id,
                accession.get(&i).map_or("NA", String::as_str),
                clean(r.context.instrument_name.as_deref().unwrap_or("NA")),
                clean(&names[id]),
                opt(r.context.charge),
                opt(r.context.nce),
                r.peptidoform.sequence.chars().count(),
                r.peptidoform.modifications.len(),
                tasks[&i].iter().cloned().collect::<Vec<_>>().join(","),
            )?;
        }
        rows.flush()?;

        let mut dims = std::fs::File::create(out.join(format!("{label}_dims.tsv")))?;
        writeln!(dims, "mode\tkind\trows\tdim")?;
        let natural_embedded = embed(&model, &natural)?;
        let unknown_embedded = embed(&model, &with_instrument(&natural, 0))?;
        let blind_embedded = embed(&model, &blind(&natural))?;
        for (mode, e) in [
            ("natural", &natural_embedded),
            ("unknown", &unknown_embedded),
            ("blind", &blind_embedded),
        ] {
            for (kind, m) in &e.kinds {
                write_matrix(&out.join(format!("{label}_{mode}_{kind}.f32")), m)?;
                writeln!(
                    dims,
                    "{mode}\t{kind}\t{}\t{}",
                    m.len(),
                    m.first().map_or(0, Vec::len)
                )?;
            }
        }
        eprintln!(
            "{label} embeddings done in {:.0}s",
            start.elapsed().as_secs_f64()
        );

        let mut tables = std::io::BufWriter::new(std::fs::File::create(
            out.join(format!("{label}_instrument_tables.tsv")),
        )?);
        writeln!(tables, "table\tid\tname\tvalues")?;
        for (table, rows) in model.instrument_embedding_tables()? {
            for (id, row) in rows.iter().enumerate() {
                let values = row.iter().map(|v| format!("{v:.6}")).collect::<Vec<_>>();
                writeln!(
                    tables,
                    "{table}\t{id}\t{}\t{}",
                    clean(names.get(id).map_or("(unused)", String::as_str)),
                    values.join(",")
                )?;
            }
        }
        tables.flush()?;

        // Instrument swap on the first SWAP_N records of each task. A structured vocabulary has
        // thousands of contexts; swap over the unknown context plus those the cohort uses.
        let swap_ids: Vec<u32> = if structured && std::env::var("SWAP_ALL").as_deref() != Ok("1") {
            std::iter::once(0)
                .chain(natural.iter().filter_map(|r| r.context.instrument_id))
                .collect::<BTreeSet<u32>>()
                .into_iter()
                .collect()
        } else {
            (0..names.len() as u32).collect()
        };
        eprintln!("{label} swap ids={}", swap_ids.len());
        let mut swap = std::io::BufWriter::new(std::fs::File::create(
            out.join(format!("{label}_swap.tsv")),
        )?);
        writeln!(swap, "task\trow\tcorpus_record_index\tnatural_id\tswap_id\tswap_instrument\trt_pred\tccs_pred\tms2_obs_cosine\tms2_vs_natural_cosine\tpeptide_vs_natural_cosine\tms2_token_vs_natural_cosine")?;
        let peptide_natural = &natural_embedded.kinds[0].1;
        let ms2_natural = natural_embedded
            .kinds
            .iter()
            .find(|(k, _)| *k == "ms2")
            .map(|(_, m)| m);
        for (task, indices) in &by_task {
            // Evenly spaced over the task's records so every dataset family contributes
            // (the cohort file is grouped by family).
            let step = (indices.len() as f64 / swap_n.max(1) as f64).max(1.0);
            let subset: Vec<usize> = (0..swap_n.min(indices.len()))
                .map(|k| position[&indices[((k as f64) * step) as usize]])
                .collect();
            if subset.is_empty() {
                continue;
            }
            let base: Vec<FoundationTrainingRecord> =
                subset.iter().map(|&p| natural[p].clone()).collect();
            let natural_preds = predict(&model, &base)?;
            for &swap_id in &swap_ids {
                let swapped = with_instrument(&base, swap_id);
                let preds = predict(&model, &swapped)?;
                let emb = embed(&model, &swapped)?;
                for (k, (&p, r)) in subset.iter().zip(&swapped).enumerate() {
                    let pred = &preds[k];
                    let obs = pred.ms2.as_deref().and_then(|m| ms2_cosine(r, m));
                    let vs_nat = match (pred.ms2.as_deref(), natural_preds[k].ms2.as_deref()) {
                        (Some(a), Some(b)) => Some(matrix_cosine(a, b)),
                        _ => None,
                    };
                    let pep_cos = cosine(&emb.kinds[0].1[k], &peptide_natural[p]);
                    let ms2_cos = ms2_natural.and_then(|m| {
                        emb.kinds
                            .iter()
                            .find(|(kind, _)| *kind == "ms2")
                            .map(|(_, e)| cosine(&e[k], &m[p]))
                    });
                    writeln!(
                        swap,
                        "{task}\t{p}\t{}\t{}\t{swap_id}\t{}\t{}\t{}\t{}\t{}\t{pep_cos:.6}\t{}",
                        order[p],
                        natural[p].context.instrument_id.unwrap_or(0),
                        clean(&names[swap_id as usize]),
                        opt(pred.rt.map(|v| format!("{v:.5}"))),
                        opt(pred.ccs.map(|v| format!("{v:.4}"))),
                        opt(obs.map(|v| format!("{v:.6}"))),
                        opt(vs_nat.map(|v| format!("{v:.6}"))),
                        opt(ms2_cos.map(|v| format!("{v:.6}"))),
                    )?;
                }
            }
        }
        swap.flush()?;
        eprintln!("{label} done in {:.0}s", start.elapsed().as_secs_f64());
    }
    println!("#FOUNDATION_EMBED=COMPLETE");
    Ok(())
}
