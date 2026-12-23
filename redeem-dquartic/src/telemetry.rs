//! Per-epoch deconvolution examples for dashboards, written to `<out>/telemetry/epoch_NNN.json`.
//!
//! Each file holds a few fixed validation samples: the MS1 and wide-window MS2 tracks
//! (linear intensity, `[track][cycle]`), the target share and the predicted share.
//! `scripts/dquartic_trackio_sync.py` turns these files, `metrics.tsv` and `steps.tsv`
//! into Trackio panels (peak maps, target-vs-predicted mirror spectra, XICs).
//! Files are written to a temporary name and renamed, so a watcher never reads a partial file.

use std::path::Path;

use anyhow::Result;
use candle_core::Device;
use candle_nn::ops::sigmoid;
use serde::Serialize;

use crate::batch::{Batch, Meta};
use crate::model::DeconvModel;

pub const SCHEMA: &str = "redeem.dquartic.telemetry/v1";

#[derive(Serialize)]
struct Example<'a> {
    #[serde(flatten)]
    meta: &'a Meta,
    ms1_mz: Vec<f32>,
    ms1_own: Vec<bool>,
    ms1: Vec<Vec<f32>>,
    ms2_mz: Vec<f32>,
    ms2: Vec<Vec<f32>>,
    target: Vec<Vec<f32>>,
    pred: Vec<Vec<f32>>,
    /// Predicted relative intensity of the matched library fragment per track (0: none).
    lib: Vec<f32>,
}

#[derive(Serialize)]
struct Report<'a> {
    schema: &'static str,
    epoch: usize,
    step: usize,
    examples: Vec<Example<'a>>,
}

/// Fixed example batches: `n` evenly spaced validation batches (sample 0 of each is reported).
pub fn picks(n_batches: usize, n: usize) -> Vec<usize> {
    let n = n.min(n_batches);
    (0..n).map(|i| i * n_batches / n).collect()
}

/// Writes the examples of `picks` for this epoch; keeps each example's `max_tracks` most
/// intense MS2 tracks.
#[allow(clippy::too_many_arguments)]
pub fn write(
    model: &DeconvModel,
    val: &[Batch],
    picks: &[usize],
    max_tracks: usize,
    dev: &Device,
    dir: &Path,
    epoch: usize,
    step: usize,
) -> Result<()> {
    let mut examples = Vec::with_capacity(picks.len());
    for &bi in picks {
        let b = val[bi].to_device(dev)?;
        let pred = sigmoid(&model.forward(&b)?)?.get(0)?.to_vec2::<f32>()?;
        let lin = |v: Vec<Vec<f32>>| -> Vec<Vec<f32>> {
            v.into_iter().map(|r| r.into_iter().map(f32::exp_m1).collect()).collect()
        };
        let real = |mask: Vec<f32>| mask.iter().filter(|&&m| m > 0.0).count();
        let (n2, n1) = (real(b.ms2_mask.get(0)?.to_vec1()?), real(b.ms1_mask.get(0)?.to_vec1()?));
        let ms2 = lin(b.ms2.get(0)?.to_vec2()?);
        let mut keep: Vec<usize> = (0..n2).collect();
        let total = |k: usize| ms2[k].iter().sum::<f32>();
        keep.sort_unstable_by(|&a, &b| total(b).total_cmp(&total(a)));
        keep.truncate(max_tracks);
        keep.sort_unstable();
        let pick = |v: &[Vec<f32>]| keep.iter().map(|&k| v[k].clone()).collect::<Vec<_>>();
        let ms2_mz: Vec<f32> = b.ms2_mz.get(0)?.to_vec1()?;
        let target: Vec<Vec<f32>> = b.target.get(0)?.to_vec2()?;
        let ms1_mz: Vec<f32> = b.ms1_mz.get(0)?.to_vec1()?;
        let ms1_own: Vec<f32> = b.ms1_own.get(0)?.to_vec1()?;
        let lib: Vec<f32> = b.ms2_lib.get(0)?.to_vec1()?;
        examples.push(Example {
            meta: &val[bi].meta[0],
            ms1_mz: ms1_mz[..n1].to_vec(),
            ms1_own: ms1_own[..n1].iter().map(|&f| f > 0.0).collect(),
            ms1: lin(b.ms1.get(0)?.to_vec2()?).into_iter().take(n1).collect(),
            ms2_mz: keep.iter().map(|&k| ms2_mz[k]).collect(),
            ms2: pick(&ms2),
            target: pick(&target),
            pred: pick(&pred),
            lib: keep.iter().map(|&k| lib[k]).collect(),
        });
    }
    std::fs::create_dir_all(dir)?;
    let path = dir.join(format!("epoch_{epoch:03}.json"));
    let partial = path.with_extension("json.partial");
    std::fs::write(&partial, serde_json::to_vec(&Report { schema: SCHEMA, epoch, step, examples })?)?;
    std::fs::rename(partial, path)?;
    Ok(())
}
