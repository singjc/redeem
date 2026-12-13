//! Evaluation helpers and prediction.

use anyhow::{bail, Context, Result};
use candle_core::Device;
use std::io::Write;
use std::path::Path;

use crate::data::{HostBatch, ManifestEntry, RunDump};
use crate::model::TraceScoreModel;

/// Area under the ROC curve (ties get the average rank).
pub fn auc(score: &[f32], label: &[u8]) -> f64 {
    let mut idx: Vec<usize> = (0..score.len()).collect();
    idx.sort_by(|&a, &b| score[a].total_cmp(&score[b]));
    let (mut rank_sum, mut pos) = (0.0f64, 0usize);
    let mut i = 0;
    while i < idx.len() {
        let mut j = i;
        while j + 1 < idx.len() && score[idx[j + 1]] == score[idx[i]] {
            j += 1;
        }
        let avg = (i + j) as f64 / 2.0 + 1.0;
        for &k in &idx[i..=j] {
            if label[k] == 1 {
                rank_sum += avg;
                pos += 1;
            }
        }
        i = j + 1;
    }
    let neg = score.len() - pos;
    if pos == 0 || neg == 0 {
        return f64::NAN;
    }
    (rank_sum - (pos * (pos + 1)) as f64 / 2.0) / (pos as f64 * neg as f64)
}

/// Validation targets at `q` paired TDC: per pair group the best target window competes with
/// the best decoy window (`scores[i]` belongs to row `i` of the groups, concatenated in order).
pub fn tdc_targets(data: &crate::data::TraceData, groups: &[u32], scores: &[f32], q: f64) -> usize {
    let mut winners: Vec<(f32, bool)> = Vec::with_capacity(groups.len());
    let mut at = 0;
    for &g in groups {
        let rows = &data.groups[g as usize];
        let (mut t, mut d) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
        for (&i, &s) in rows.iter().zip(&scores[at..at + rows.len()]) {
            if data.examples[i as usize].decoy { d = d.max(s) } else { t = t.max(s) }
        }
        at += rows.len();
        winners.push(if t >= d { (t, false) } else { (d, true) });
    }
    winners.sort_by(|a, b| b.0.total_cmp(&a.0));
    let (mut targets, mut decoys, mut best) = (0usize, 0usize, 0usize);
    for &(_, decoy) in &winners {
        if decoy { decoys += 1 } else { targets += 1 }
        if (decoys + 1) as f64 / targets.max(1) as f64 <= q {
            best = targets;
        }
    }
    best
}

/// Logits and embeddings of host batches.
pub fn score(
    model: &TraceScoreModel,
    batch: &HostBatch,
    device: &Device,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let (logit, emb) = model.forward(&batch.inputs(device)?)?;
    Ok((
        logit.to_vec1::<f32>()?,
        emb.flatten_all()?.to_vec1::<f32>()?,
    ))
}

/// Writes `<out>/<basename of stem>.pred.f32` (`[n, 1 + E]`, column 0 = logit) for every row of
/// every run in the manifest.
pub fn predict(
    model: &TraceScoreModel,
    entries: &[ManifestEntry],
    out: &Path,
    batch: usize,
    device: &Device,
) -> Result<()> {
    std::fs::create_dir_all(out)?;
    let e = model.cfg.embedding;
    for entry in entries {
        let mut dump = RunDump::open(&entry.stem)?;
        // Scalars the model expects beyond the dump's own columns come from the labels TSV.
        let extra: Vec<String> = model
            .cfg
            .scalar_names
            .iter()
            .filter(|n| !dump.scalar_names.contains(n))
            .cloned()
            .collect();
        if !extra.is_empty() {
            let labels = entry.labels.as_ref().with_context(|| {
                format!("{}: the model needs {extra:?} from a labels TSV", entry.stem)
            })?;
            dump.attach_columns(labels, &extra)?;
        }
        if dump.scalar_names != model.cfg.scalar_names {
            bail!("{}: scalars {:?}, model expects {:?}", entry.stem, dump.scalar_names, model.cfg.scalar_names);
        }
        let runs = std::slice::from_ref(&dump);
        let name = Path::new(&entry.stem)
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default();
        let mut file =
            std::io::BufWriter::new(std::fs::File::create(out.join(format!("{name}.pred.f32")))?);
        for start in (0..dump.n).step_by(batch) {
            let rows: Vec<(u32, u32)> = (start..(start + batch).min(dump.n))
                .map(|r| (0, r as u32))
                .collect();
            let mut b = HostBatch::gather(runs, &rows);
            if model.cfg.fill_gaps {
                crate::data::fill_batch_gaps(&mut b);
            }
            let (logit, emb) = score(model, &b, device)?;
            for (i, l) in logit.iter().enumerate() {
                file.write_all(&l.to_le_bytes())?;
                for v in &emb[i * e..(i + 1) * e] {
                    file.write_all(&v.to_le_bytes())?;
                }
            }
        }
        file.flush()?;
        log::info!("predicted {} rows of {}", dump.n, entry.stem);
    }
    Ok(())
}
