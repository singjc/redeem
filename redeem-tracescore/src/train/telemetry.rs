//! Per-epoch validation telemetry for dashboards, written to `<out>/telemetry/epoch_NNN.json`.
//!
//! Each file holds a score sample of the validation windows (logit, label, decoy flag) and a
//! few fixed validation pair groups. Per window of a group: label, decoy flag, logit, raw
//! scalars, library intensity per fragment slot, and the fragment and MS1 traces (linear
//! intensity, summed over ion mobility, `[slot][rt bin]`). `scripts/tracescore_trackio_sync.py`
//! turns these files, `train_log.tsv` and `steps.tsv` into Trackio panels.
//! Files are written to a temporary name and renamed, so a watcher never reads a partial file.

use std::path::Path;

use anyhow::Result;
use candle_core::Device;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde::Serialize;

use crate::data::TraceData;
use crate::model::TraceScoreModel;
use crate::train::eval;
use crate::{FMETA, FMETA_SIZE, FRAGMENTS, FRAG_SIZE, IM_BINS, MS1_CHANNELS, MS1_SIZE, RT_BINS};

pub const SCHEMA: &str = "redeem.tracescore.telemetry/v1";
/// Validation windows kept in the score sample.
const SAMPLE: usize = 20_000;
/// Windows kept per example group (positives first, then the highest logits).
const WINDOWS: usize = 16;

#[derive(Serialize)]
struct Window {
    label: u8,
    decoy: bool,
    logit: f32,
    scalars: Vec<f32>,
    lib: Vec<f32>,
    frag: Vec<Vec<f32>>,
    ms1: Vec<Vec<f32>>,
}

#[derive(Serialize)]
struct Group {
    run: String,
    windows: Vec<Window>,
}

#[derive(Serialize)]
struct Sample {
    logit: Vec<f32>,
    label: Vec<u8>,
    decoy: Vec<bool>,
}

#[derive(Serialize)]
struct Report<'a> {
    schema: &'static str,
    epoch: usize,
    step: usize,
    scalar_names: &'a [String],
    sample: Sample,
    groups: Vec<Group>,
}

/// Pair-group metrics of validation logits (`scores[i]` belongs to row `i` of the validation
/// groups, concatenated in order). Over groups with a positive window: the share whose top
/// window is positive, and the share where a decoy window outscores every positive window.
pub fn group_metrics(data: &TraceData, val_groups: &[u32], scores: &[f32]) -> (f64, f64) {
    let (mut groups, mut top1, mut decoy_wins, mut at) = (0usize, 0usize, 0usize, 0usize);
    for &g in val_groups {
        let rows = &data.groups[g as usize];
        let s = &scores[at..at + rows.len()];
        at += rows.len();
        let (mut pos, mut other, mut decoy) = (f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY);
        for (&i, &v) in rows.iter().zip(s) {
            let e = data.examples[i as usize];
            if e.label == 1 {
                pos = pos.max(v);
            } else {
                other = other.max(v);
                if e.decoy {
                    decoy = decoy.max(v);
                }
            }
        }
        if pos == f32::NEG_INFINITY {
            continue;
        }
        groups += 1;
        top1 += usize::from(pos > other);
        decoy_wins += usize::from(decoy > pos);
    }
    let n = groups.max(1) as f64;
    (top1 as f64 / n, decoy_wins as f64 / n)
}

/// Up to `n` validation groups with a positive and a decoy window, evenly spaced, so the same
/// groups are shown every epoch.
pub fn picks(data: &TraceData, val_groups: &[u32], n: usize) -> Vec<u32> {
    let usable: Vec<u32> = val_groups
        .iter()
        .copied()
        .filter(|&g| {
            let rows = &data.groups[g as usize];
            let e = |i: &u32| data.examples[*i as usize];
            rows.iter().any(|i| e(i).label == 1) && rows.iter().any(|i| e(i).decoy)
        })
        .collect();
    let n = n.min(usable.len());
    (0..n).map(|i| usable[i * usable.len() / n]).collect()
}

/// Writes the telemetry of this epoch. `val_rows` and `scores` are the validation windows and
/// their logits.
#[allow(clippy::too_many_arguments)]
pub fn write(
    model: &TraceScoreModel,
    data: &TraceData,
    val_rows: &[u32],
    scores: &[f32],
    picks: &[u32],
    device: &Device,
    dir: &Path,
    epoch: usize,
    step: usize,
) -> Result<()> {
    let stride = val_rows.len().div_ceil(SAMPLE).max(1);
    let mut sample = Sample { logit: Vec::new(), label: Vec::new(), decoy: Vec::new() };
    for (k, &i) in val_rows.iter().enumerate().step_by(stride) {
        let e = data.examples[i as usize];
        sample.logit.push(scores[k]);
        sample.label.push(e.label);
        sample.decoy.push(e.decoy);
    }
    let mut rng = ChaCha8Rng::seed_from_u64(0);
    let mut groups = Vec::with_capacity(picks.len());
    for &g in picks {
        let rows = &data.groups[g as usize];
        let b = data.batch(rows, None, &mut rng);
        let (logit, _) = eval::score(model, &b, device)?;
        let mut order: Vec<usize> = (0..rows.len()).collect();
        let label = |j: usize| data.examples[rows[j] as usize].label;
        order.sort_by(|&a, &c| label(c).cmp(&label(a)).then(logit[c].total_cmp(&logit[a])));
        // Keep the best decoy window even when targets fill the slots.
        let best_decoy = order.iter().position(|&j| data.examples[rows[j] as usize].decoy);
        if let Some(p) = best_decoy.filter(|&p| p >= WINDOWS) {
            order.swap(WINDOWS - 1, p);
        }
        order.truncate(WINDOWS);
        let linear = |v: &[f32]| v.iter().map(|x| x.exp_m1()).sum::<f32>();
        let windows = order
            .into_iter()
            .map(|j| {
                let e = data.examples[rows[j] as usize];
                let frag = &b.frag[j * FRAG_SIZE..(j + 1) * FRAG_SIZE];
                let ms1 = &b.ms1[j * MS1_SIZE..(j + 1) * MS1_SIZE];
                let fmeta = &b.fmeta[j * FMETA_SIZE..(j + 1) * FMETA_SIZE];
                Window {
                    label: e.label,
                    decoy: e.decoy,
                    logit: logit[j],
                    scalars: b.scalars[j * b.k..(j + 1) * b.k].to_vec(),
                    lib: (0..FRAGMENTS).map(|f| fmeta[f * FMETA]).collect(),
                    frag: (0..FRAGMENTS)
                        .map(|f| {
                            (0..RT_BINS)
                                .map(|t| {
                                    let at = (f * RT_BINS + t) * IM_BINS;
                                    linear(&frag[at..at + IM_BINS])
                                })
                                .collect()
                        })
                        .collect(),
                    ms1: (0..MS1_CHANNELS)
                        .map(|c| ms1[c * RT_BINS..(c + 1) * RT_BINS].iter().map(|x| x.exp_m1()).collect())
                        .collect(),
                }
            })
            .collect();
        let run = &data.runs[data.examples[rows[0] as usize].run as usize].stem;
        let run = Path::new(run).file_name().map_or_else(String::new, |s| s.to_string_lossy().into_owned());
        groups.push(Group { run, windows });
    }
    std::fs::create_dir_all(dir)?;
    let path = dir.join(format!("epoch_{epoch:03}.json"));
    let partial = path.with_extension("json.partial");
    let report = Report { schema: SCHEMA, epoch, step, scalar_names: &data.scalar_names, sample, groups };
    std::fs::write(&partial, serde_json::to_vec(&report)?)?;
    std::fs::rename(partial, path)?;
    Ok(())
}
