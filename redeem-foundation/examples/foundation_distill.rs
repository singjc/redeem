//! Distil a foundation teacher into a small fast student checkpoint.
//!
//! foundation_distill --peptides peptides.yaml --output STUDENT_DIR
//!     (--teacher-checkpoint TEACHER_DIR | --labels teacher_response.yaml)
//!     [--config distill.yaml] [--size tiny|small|medium] [--train-threads N]
//!
//! Corpus mode (replaces --peptides/--labels; requires --teacher-checkpoint):
//!     --corpus-run prepared_run.yaml --sample N [--sample-seed S]
//!     [--exclude-meta cohort_meta.tsv]
//! With `--sample-out request.yaml` the sampled peptides are written as a
//! batch-prediction request and the process exits: the memory-hungry corpus pass then
//! runs once, and labelling/training jobs reuse the request without the corpus.
//! TRAIN-partition records are converted to prediction requests, rows whose
//! (sequence, charge) appears in the exclusion meta TSV are dropped (so evaluation
//! cohorts stay unseen), N are sampled deterministically, and the teacher labels them.
//!
//! Embedding distillation (requires --teacher-checkpoint):
//!     [--embedding-relational W] [--embedding-projection W]
//!
//! `peptides.yaml` uses the batch-prediction request schema (rows of sequence,
//! modifications, charge, precursor_mz, nce, instrument); peaks/rt are ignored. With
//! `--teacher-checkpoint` a unified Model teacher labels the peptides live. With
//! `--labels`, a cached `foundation_batch_predict` response for the same request is used
//! instead, so training can be re-run without the slow teacher. `--train-threads` caps
//! training parallelism: the student's small matrices do not scale past a few threads.
//! The student is a standard Model checkpoint for
//! `foundation_batch_predict --checkpoint STUDENT_DIR`.
use anyhow::{bail, ensure, Context, Result};
use candle_core::Device;
use redeem_core::PredictionOutput;
use redeem_foundation::batch_prediction::{
    input_fingerprint, BatchPredictionRequest, BatchPredictionResponse,
};
use redeem_foundation::distill::{
    distill_from_records, labelled_record, record_prediction_input, small_student_config,
    teacher_labelled_records, DistillConfig,
};
use redeem_foundation::experiment::Partition;
use redeem_foundation::rng::SplitMix64;
use redeem_foundation::training::load_foundation_records_from_run_partition;
use redeem_foundation::Model;
use redeem_foundation::PeptideBackbone;
use std::{collections::HashMap, path::Path, time::Instant};

fn main() -> Result<()> {
    env_logger::init();
    ensure!(
        std::env::var_os("SLURM_JOB_ID").is_some(),
        "BLOCKED: foundation_distill must run on Codon through Slurm; submit the job with sbatch instead of running this executable locally"
    );
    let mut args = std::env::args().skip(1);
    let mut options = HashMap::new();
    while let Some(key) = args.next() {
        ensure!(
            [
                "--teacher-checkpoint",
                "--labels",
                "--peptides",
                "--output",
                "--config",
                "--size",
                "--train-threads",
                "--corpus-run",
                "--sample",
                "--sample-seed",
                "--exclude-meta",
                "--sample-out",
                "--embedding-relational",
                "--embedding-projection",
                "--ms2-attn-layers",
                "--ccs-attn-layers",
                "--ms2-context-dropout",
                "--context-free-ccs",
                "--transformer-layers"
            ]
            .contains(&key.as_str()),
            "unknown option {key}"
        );
        options.insert(key, args.next().context("option requires a value")?);
    }
    let get = |k: &str| options.get(k).with_context(|| format!("missing {k}"));
    let mut config: DistillConfig = match options.get("--config") {
        Some(p) => serde_yaml::from_str(&std::fs::read_to_string(p)?)?,
        None => DistillConfig::default(),
    };
    if let Some(w) = options.get("--embedding-relational") {
        config.embedding_relational_weight = w.parse().context("--embedding-relational")?;
    }
    if let Some(w) = options.get("--embedding-projection") {
        config.embedding_projection_weight = w.parse().context("--embedding-projection")?;
    }
    let mut student = small_student_config();
    match options.get("--size").map(String::as_str).unwrap_or("small") {
        "small" => {}
        "tiny" => {
            student.peptide.model_dim = 64;
            student.peptide.transformer_ff_dim = 128;
            student.peptide.transformer_layers = 2;
            student.peptide.graph_hidden_dim = 32;
        }
        "medium" => {
            student.peptide.model_dim = 256;
            student.peptide.num_attention_heads = 8;
            student.peptide.transformer_ff_dim = 512;
            student.peptide.transformer_layers = 4;
            student.peptide.graph_hidden_dim = 128;
        }
        // Minimal residue-pair student: keeps the pair contact grid that CCS and
        // context-conditioned MS2 need, but at ~1/3 the deployed pair cost (speed probe).
        "small_pair" => {
            student.peptide_backbone = PeptideBackbone::ResiduePairTaskTokens;
            student.peptide.model_dim = 160;
            student.peptide.num_attention_heads = 4;
            student.peptide.transformer_ff_dim = 320;
            student.peptide.transformer_layers = 2;
            student.peptide.graph_hidden_dim = 64;
            student.peptide.graph_layers = 2;
            student.peptide.pair_dim = Some(24);
            student.peptide.pair_ff_dim = Some(64);
            // NOTE: charge_invariant_rt + acquisition_invariant_ccs were tried here (commit
            // 7651d5c2) to fix the full-context CCS blowup (137 vs 12 unknown-context), but
            // MEASURED WORSE: they mask the CCS/RT tokens from the MS2 task token, a learned
            // pathway CCS relied on, dropping ground-truth CCS to 32.2 (vs 12.2). The correct
            // fix is inference-time acquisition-free serving for RT/CCS, not these masks.
            // See faster_student_results.md (VERDICT 2).
        }
        other => bail!("unknown --size {other} (tiny|small|medium|small_pair)"),
    }
    if let Some(n) = options.get("--ms2-attn-layers") {
        student.peptide.ms2_head_attention_layers = n.parse().context("--ms2-attn-layers")?;
    }
    if let Some(p) = options.get("--ms2-context-dropout") {
        student.peptide.ms2_context_dropout = p.parse().context("--ms2-context-dropout")?;
    }
    if let Some(n) = options.get("--ccs-attn-layers") {
        student.peptide.ccs_head_attention_layers = n.parse().context("--ccs-attn-layers")?;
    }
    if let Some(v) = options.get("--context-free-ccs") {
        student.peptide.context_free_ccs_trunk = v.parse().context("--context-free-ccs")?;
    }
    if let Some(n) = options.get("--transformer-layers") {
        // For the residue-pair backbone this is the number of pair interaction blocks (L);
        // halving 2->1 is the dominant architectural speed lever (~2x, pair cost ~linear in L).
        student.peptide.transformer_layers = n.parse().context("--transformer-layers")?;
    }
    let t = Instant::now();
    let teacher = options
        .get("--teacher-checkpoint")
        .map(|path| {
            Model::load(path, Device::Cpu)
                .context("--teacher-checkpoint must be a FoundationModel checkpoint")
        })
        .transpose()?;
    let records = if let Some(run_yaml) = options.get("--corpus-run") {
        let sample: usize = get("--sample")?.parse().context("--sample")?;
        let seed: u64 = options
            .get("--sample-seed")
            .map(|s| s.parse().context("--sample-seed"))
            .transpose()?
            .unwrap_or(20261227);
        let excluded = match options.get("--exclude-meta") {
            Some(path) => exclusion_keys(path)?,
            None => std::collections::HashSet::new(),
        };
        let corpus = load_foundation_records_from_run_partition(run_yaml, Partition::Train)?;
        let total = corpus.len();
        // Memory-lean pass over a corpus that already fills most of the node: dedupe by a
        // 64-bit request hash and keep only candidate indices; requests are built for the
        // sampled subset alone.
        let mut seen = std::collections::HashSet::new();
        let mut candidates: Vec<usize> = Vec::new();
        for (index, record) in corpus.iter().enumerate() {
            use std::hash::{Hash, Hasher};
            let charge = record.context.charge.unwrap_or(0);
            // Batch-prediction rows carry charge with precursor m/z; skip records that
            // cannot become valid rows instead of failing a 150k-row request later.
            if charge <= 0
                || !record
                    .context
                    .precursor_mz
                    .is_some_and(|mz| mz.is_finite() && mz > 0.0)
            {
                continue;
            }
            if excluded.contains(&(record.peptidoform.sequence.clone(), charge)) {
                continue;
            }
            let mut hasher = std::collections::hash_map::DefaultHasher::new();
            record.peptidoform.sequence.hash(&mut hasher);
            for m in &record.peptidoform.modifications {
                m.residue_index.hash(&mut hasher);
                m.unimod_id.hash(&mut hasher);
                m.mass_delta.to_bits().hash(&mut hasher);
            }
            charge.hash(&mut hasher);
            record.context.instrument_id.hash(&mut hasher);
            record
                .context
                .nce
                .map(|v| (v * 10.0).round() as i64)
                .hash(&mut hasher);
            if seen.insert(hasher.finish()) {
                candidates.push(index);
            }
        }
        let distinct = candidates.len();
        SplitMix64(seed).shuffle(&mut candidates);
        candidates.truncate(sample);
        let inputs: Vec<_> = candidates
            .iter()
            .map(|&index| record_prediction_input(&corpus[index]))
            .collect();
        drop(corpus);
        ensure!(!inputs.is_empty(), "no corpus peptides left after sampling");
        eprintln!(
            "corpus TRAIN: {total} records -> {} distinct unseen requests -> {} sampled in {:.0}s",
            distinct,
            inputs.len(),
            t.elapsed().as_secs_f64()
        );
        if let Some(path) = options.get("--sample-out") {
            let yaml = request_yaml(&inputs);
            // The written request must satisfy the same validation labelling will apply.
            let parsed: BatchPredictionRequest =
                serde_yaml::from_str(&yaml).context("re-parse generated request")?;
            parsed.validate().context("generated request is invalid")?;
            std::fs::write(path, yaml).with_context(|| format!("write {path}"))?;
            eprintln!("wrote {} request rows to {path}", inputs.len());
            return Ok(());
        }
        let teacher = teacher
            .as_ref()
            .context("--corpus-run requires --teacher-checkpoint (or --sample-out)")?;
        teacher_labelled_records(teacher, &inputs, config.teacher_batch_size)?
    } else {
        let request: BatchPredictionRequest =
            serde_yaml::from_str(&std::fs::read_to_string(get("--peptides")?)?)?;
        let inputs = request.prediction_inputs()?;
        match options.get("--labels") {
            Some(path) => {
                let response: BatchPredictionResponse =
                    serde_yaml::from_str(&std::fs::read_to_string(path)?)
                        .with_context(|| format!("parse teacher labels {path}"))?;
                let by_id: HashMap<_, _> = response
                    .rows
                    .into_iter()
                    .map(|r| (r.id.clone(), r))
                    .collect();
                ensure!(
                    by_id.len() == request.rows.len(),
                    "labels must cover every peptide row"
                );
                request
                .rows
                .iter()
                .zip(&inputs)
                .map(|(row, input)| {
                    let label = by_id
                        .get(&row.id)
                        .with_context(|| format!("no teacher label for row {}", row.id))?;
                    ensure!(
                        label.input_fingerprint.as_deref() == Some(&input_fingerprint(input)),
                        "teacher label for row {} was predicted from different model inputs \
                         (or has no input_fingerprint); regenerate {path} with foundation_batch_predict",
                        row.id
                    );
                    let output = PredictionOutput {
                        rt: label.predicted_rt,
                        ccs: label.predicted_ccs,
                        ms2: label.predicted_ms2.clone(),
                    };
                    labelled_record(input, output)
                })
                .collect::<Result<Vec<_>>>()?
            }
            None => {
                let teacher = teacher
                    .as_ref()
                    .context("either --labels or --teacher-checkpoint is required")?;
                teacher_labelled_records(teacher, &inputs, config.teacher_batch_size)?
            }
        }
    };
    eprintln!(
        "teacher labels for {} peptides ready in {:.0}s",
        records.len(),
        t.elapsed().as_secs_f64()
    );
    let output = Path::new(get("--output")?);
    let train = || {
        distill_from_records(
            records,
            student,
            &config,
            output,
            Device::Cpu,
            teacher.as_ref(),
        )
    };
    let summary = match options.get("--train-threads") {
        Some(n) => rayon::ThreadPoolBuilder::new()
            .num_threads(n.parse().context("--train-threads must be a number")?)
            .build()?
            .install(train)?,
        None => train()?,
    };
    std::fs::write(
        output.join("distill_summary.yaml"),
        serde_yaml::to_string(&summary)?,
    )?;
    eprintln!(
        "distilled {} train / {} validation peptides in {:.0}s; validation: {:?}",
        summary.train_records,
        summary.validation_records,
        t.elapsed().as_secs_f64(),
        summary.validation
    );
    Ok(())
}

/// Render prediction inputs as a `schema_version: 1` batch-prediction request, the exact
/// format `--peptides` and `foundation_batch_predict --request` consume.
fn request_yaml(inputs: &[redeem_core::PredictionInput]) -> String {
    use redeem_core::ModificationSite;
    let mut out = String::from("schema_version: 1\nrows:\n");
    for (i, input) in inputs.iter().enumerate() {
        out.push_str(&format!("  - id: p{i}\n    sequence: {}\n", input.sequence));
        if !input.modifications.is_empty() {
            out.push_str("    modifications:\n");
            let length = input.sequence.chars().count();
            for m in &input.modifications {
                let position = match m.site {
                    ModificationSite::Residue(index) => index + 1,
                    ModificationSite::NTerm => 0,
                    ModificationSite::CTerm => length + 1,
                };
                out.push_str(&format!(
                    "      - {{position: {position}, mass_delta: {}{}}}\n",
                    m.mass_delta,
                    m.unimod_id
                        .map(|u| format!(", unimod_id: {u}"))
                        .unwrap_or_default()
                ));
            }
        }
        if let Some(charge) = input.charge {
            out.push_str(&format!("    charge: {charge}\n"));
        }
        if let Some(mz) = input.precursor_mz {
            out.push_str(&format!("    precursor_mz: {mz}\n"));
        }
        if let Some(nce) = input.nce {
            out.push_str(&format!("    nce: {nce}\n"));
        }
        if let Some(instrument) = &input.instrument_name {
            out.push_str(&format!("    instrument: {instrument:?}\n"));
        }
        // `peaks` has no serde default; an explicit empty list keeps the row parseable.
        out.push_str("    peaks: []\n");
    }
    out
}

/// (sequence, charge) keys from a scorecard meta TSV (columns `sequence` and `charge`),
/// so evaluation-cohort peptides never enter distillation training.
fn exclusion_keys(path: &str) -> Result<std::collections::HashSet<(String, i32)>> {
    let text = std::fs::read_to_string(path).with_context(|| format!("read {path}"))?;
    let mut lines = text.lines().filter(|l| !l.starts_with('#'));
    let header: Vec<&str> = lines
        .next()
        .context("empty exclusion meta TSV")?
        .split('\t')
        .collect();
    let column = |name: &str| {
        header
            .iter()
            .position(|c| *c == name)
            .with_context(|| format!("exclusion meta TSV has no `{name}` column"))
    };
    let (sequence, charge) = (column("sequence")?, column("charge")?);
    let mut keys = std::collections::HashSet::new();
    for line in lines {
        let cells: Vec<&str> = line.split('\t').collect();
        if let (Some(s), Some(c)) = (cells.get(sequence), cells.get(charge)) {
            keys.insert((s.to_string(), c.parse().unwrap_or(0)));
        }
    }
    ensure!(!keys.is_empty(), "no exclusion keys parsed from {path}");
    Ok(keys)
}
