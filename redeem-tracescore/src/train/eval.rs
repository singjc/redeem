//! Evaluation helpers and prediction.

use anyhow::Result;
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
        let dump = RunDump::open(&entry.stem)?;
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
            let (logit, emb) = score(model, &HostBatch::gather(runs, &rows), device)?;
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
