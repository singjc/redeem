//! Training data: dumps, labels, pair groups and batches.

pub mod augment;
pub mod dump_v2;

use anyhow::{bail, Context, Result};
use candle_core::{Device, Tensor};
use rand::Rng;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

pub use dump_v2::{finite, read_train_labels, RunDump};

use crate::{FMETA, FMETA_SIZE, FRAGMENTS, FRAG_SIZE, MS1_SIZE};

/// One run and pass in a manifest.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ManifestEntry {
    pub dataset: String,
    /// Dump stem (`<dir>/<run>.<pass>`).
    pub stem: String,
    /// Training labels (`row`, `label`, `group`); not needed for prediction.
    #[serde(default)]
    pub labels: Option<PathBuf>,
}

pub fn read_manifest(path: &Path) -> Result<Vec<ManifestEntry>> {
    let file = std::fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
    serde_json::from_reader(file).with_context(|| format!("parse {}", path.display()))
}

/// One labelled window.
#[derive(Debug, Clone, Copy)]
pub struct Example {
    pub run: u32,
    pub row: u32,
    /// 1 positive, 0 negative, [`UNLABELLED`] (kept only for the bag objective).
    pub label: u8,
    /// Dense pair group index.
    pub group: u32,
    /// Decoy window (false when the labels have no `decoy` column).
    pub decoy: bool,
    /// Dense bag (run and precursor) index.
    pub bag: u32,
}

/// Label of windows without a training label (label -1 in the TSV).
pub const UNLABELLED: u8 = 255;

/// How [`TraceData::load`] reads the manifests.
#[derive(Debug, Clone, Default)]
pub struct LoadOptions {
    /// Keep windows with label -1 (the bag objective needs every candidate of a precursor).
    pub keep_unlabelled: bool,
    /// Labels TSV columns appended as scalars (for example `network_score`).
    pub extra_scalars: Vec<String>,
    /// Interpolate unsampled RT bins (see [`augment::fill_gaps`]).
    pub fill_gaps: bool,
}

/// Labelled windows of many runs, grouped by target-decoy pair.
pub struct TraceData {
    pub runs: Vec<RunDump>,
    pub examples: Vec<Example>,
    /// Example indices per pair group.
    pub groups: Vec<Vec<u32>>,
    pub scalar_names: Vec<String>,
    pub run_names: Vec<String>,
    pub fill_gaps: bool,
}

/// Interpolates unsampled RT bins of the fragment traces and of the MS1 monoisotope trace of
/// every row of `b`.
pub fn fill_batch_gaps(b: &mut HostBatch) {
    use crate::{FRAGMENTS, IM_BINS, RT_BINS};
    for i in 0..b.n {
        augment::fill_gaps(&mut b.frag[i * FRAG_SIZE..(i + 1) * FRAG_SIZE], FRAGMENTS, RT_BINS, IM_BINS);
        augment::fill_gaps(&mut b.ms1[i * MS1_SIZE..i * MS1_SIZE + RT_BINS], 1, RT_BINS, 1);
    }
}

impl TraceData {
    /// Loads the windows of every manifest entry (labels 0 and 1, and -1 with
    /// `keep_unlabelled`).
    pub fn load(entries: &[ManifestEntry], opts: &LoadOptions) -> Result<Self> {
        let mut runs = Vec::new();
        let mut examples = Vec::new();
        let mut group_ids: HashMap<(u32, u64), u32> = HashMap::new();
        let mut bag_ids: HashMap<(u32, u64, bool), u32> = HashMap::new();
        let mut groups: Vec<Vec<u32>> = Vec::new();
        for entry in entries {
            let mut dump = RunDump::open(&entry.stem)?;
            let labels_path = entry
                .labels
                .as_ref()
                .with_context(|| format!("{}: no labels", entry.stem))?;
            dump.attach_columns(labels_path, &opts.extra_scalars)?;
            let run = runs.len() as u32;
            for l in read_train_labels(labels_path)? {
                if l.label < 0 && !opts.keep_unlabelled {
                    continue;
                }
                let row = l.row;
                if row as usize >= dump.n {
                    bail!(
                        "{}: label row {row} beyond {} dump rows",
                        labels_path.display(),
                        dump.n
                    );
                }
                let next = groups.len() as u32;
                let g = *group_ids.entry((run, l.group)).or_insert(next);
                if g == next {
                    groups.push(Vec::new());
                }
                let next = bag_ids.len() as u32;
                let bag = *bag_ids.entry((run, l.precursor, l.decoy)).or_insert(next);
                groups[g as usize].push(examples.len() as u32);
                examples.push(Example {
                    run,
                    row,
                    label: if l.label < 0 { UNLABELLED } else { l.label as u8 },
                    group: g,
                    decoy: l.decoy,
                    bag,
                });
            }
            runs.push(dump);
        }
        let first = runs.first().context("empty manifest")?;
        let (scalar_names, run_names) = (first.scalar_names.clone(), first.run_names.clone());
        for r in &runs {
            if r.scalar_names != scalar_names || r.run_names != run_names {
                bail!(
                    "{}: scalar or run descriptor names differ from {}",
                    r.stem,
                    first.stem
                );
            }
        }
        Ok(Self {
            runs,
            examples,
            groups,
            scalar_names,
            run_names,
            fill_gaps: opts.fill_gaps,
        })
    }

    pub fn positives(&self) -> usize {
        self.examples.iter().filter(|e| e.label == 1).count()
    }

    /// Assembles a batch of examples. With `thinning`, each row gets Poisson thinning with
    /// probability `share` at a log-uniform keep fraction in `[min, 1]`.
    pub fn batch<R: Rng>(
        &self,
        indices: &[u32],
        thinning: Option<(f64, f64)>,
        rng: &mut R,
    ) -> HostBatch {
        let rows: Vec<(u32, u32)> = indices
            .iter()
            .map(|&i| (self.examples[i as usize].run, self.examples[i as usize].row))
            .collect();
        let mut b = HostBatch::gather(&self.runs, &rows);
        if let Some((share, min)) = thinning {
            for i in 0..rows.len() {
                if rng.r#gen::<f64>() < share {
                    let keep = augment::keep_fraction(min, rng);
                    augment::thin_log1p(&mut b.frag[i * FRAG_SIZE..(i + 1) * FRAG_SIZE], keep, rng);
                    augment::thin_log1p(&mut b.ms1[i * MS1_SIZE..(i + 1) * MS1_SIZE], keep, rng);
                }
            }
        }
        if self.fill_gaps {
            fill_batch_gaps(&mut b);
        }
        let mut dense: HashMap<u32, u32> = HashMap::new();
        let mut bags: HashMap<u32, u32> = HashMap::new();
        for &i in indices {
            let e = self.examples[i as usize];
            b.label.push(if e.label == 1 { 1.0 } else { 0.0 });
            let next = dense.len() as u32;
            b.group.push(*dense.entry(e.group).or_insert(next));
            let next = bags.len() as u32;
            let bag = *bags.entry(e.bag).or_insert(next);
            if bag == next {
                b.bag_target.push(if e.decoy { 0.0 } else { 1.0 });
                b.bag_group.push(*b.group.last().unwrap());
            }
            b.bag.push(bag);
        }
        b.groups = dense.len();
        b.bags = bags.len();
        b
    }
}

/// Model inputs and (optionally) labels of a batch, on the host.
#[derive(Debug, Default, Clone)]
pub struct HostBatch {
    pub n: usize,
    pub k: usize,
    pub r: usize,
    pub frag: Vec<f32>,
    pub ms1: Vec<f32>,
    pub fmeta: Vec<f32>,
    pub scalars: Vec<f32>,
    pub run: Vec<f32>,
    pub label: Vec<f32>,
    /// Dense group index per row (local to the batch).
    pub group: Vec<u32>,
    pub groups: usize,
    /// Dense bag (precursor) index per row (local to the batch).
    pub bag: Vec<u32>,
    pub bags: usize,
    /// Per bag: 1 target, 0 decoy.
    pub bag_target: Vec<f32>,
    /// Per bag: its dense group index.
    pub bag_group: Vec<u32>,
}

impl HostBatch {
    /// Copies the inputs of `(run, row)` pairs.
    pub fn gather(runs: &[RunDump], rows: &[(u32, u32)]) -> Self {
        let n = rows.len();
        let k = runs[0].scalars();
        let r = runs[0].run.len();
        let mut b = HostBatch {
            n,
            k,
            r,
            frag: vec![0.0; n * FRAG_SIZE],
            ms1: vec![0.0; n * MS1_SIZE],
            fmeta: vec![0.0; n * FMETA_SIZE],
            scalars: vec![0.0; n * k],
            run: Vec::with_capacity(n * r),
            ..Default::default()
        };
        for (i, &(run, row)) in rows.iter().enumerate() {
            let d = &runs[run as usize];
            let row = row as usize;
            d.frag_row(row, &mut b.frag[i * FRAG_SIZE..(i + 1) * FRAG_SIZE]);
            d.ms1_row(row, &mut b.ms1[i * MS1_SIZE..(i + 1) * MS1_SIZE]);
            d.fmeta_row(row, &mut b.fmeta[i * FMETA_SIZE..(i + 1) * FMETA_SIZE]);
            d.scalars_row(row, &mut b.scalars[i * k..(i + 1) * k]);
            b.run.extend(d.run.iter().map(|&x| finite(x)));
        }
        b
    }

    pub fn inputs(&self, device: &Device) -> candle_core::Result<Inputs> {
        use crate::{IM_BINS, MS1_CHANNELS, RT_BINS};
        Ok(Inputs {
            frag: Tensor::from_slice(&self.frag, (self.n, FRAGMENTS, RT_BINS, IM_BINS), device)?,
            ms1: Tensor::from_slice(&self.ms1, (self.n, MS1_CHANNELS, RT_BINS), device)?,
            fmeta: Tensor::from_slice(&self.fmeta, (self.n, FRAGMENTS, FMETA), device)?,
            scalars: Tensor::from_slice(&self.scalars, (self.n, self.k), device)?,
            run: Tensor::from_slice(&self.run, (self.n, self.r), device)?,
        })
    }
}

/// Model inputs on a device, with the ONNX contract shapes.
pub struct Inputs {
    /// `[B,12,32,8]` log1p intensities.
    pub frag: Tensor,
    /// `[B,3,32]` log1p intensities.
    pub ms1: Tensor,
    /// `[B,12,5]` fragment metadata.
    pub fmeta: Tensor,
    /// `[B,K]` raw window scalars.
    pub scalars: Tensor,
    /// `[B,R]` raw run descriptors.
    pub run: Tensor,
}

/// Mean and inverse SD per column. Constant columns and columns whose name contains `mask` get an
/// inverse SD of 0 (dropped).
pub fn column_stats(
    values: &[f32],
    width: usize,
    names: Option<&[String]>,
) -> (Vec<f32>, Vec<f32>) {
    let rows = if width == 0 { 0 } else { values.len() / width };
    let mut mean = vec![0.0f64; width];
    let mut sq = vec![0.0f64; width];
    for r in 0..rows {
        for c in 0..width {
            let v = f64::from(values[r * width + c]);
            mean[c] += v;
            sq[c] += v * v;
        }
    }
    let n = rows.max(1) as f64;
    let mut m = vec![0.0f32; width];
    let mut inv = vec![0.0f32; width];
    for c in 0..width {
        let mu = mean[c] / n;
        let var = (sq[c] / n - mu * mu).max(0.0);
        let drop = names.is_some_and(|n| n[c].contains("mask"));
        // Dropped columns get mean 0 too, so `(x - mean) * 0` cannot overflow to inf * 0.
        if drop || var < 1e-12 || !mu.is_finite() || !var.is_finite() {
            continue;
        }
        m[c] = mu as f32;
        inv[c] = (1.0 / var.sqrt()) as f32;
    }
    (m, inv)
}

/// Metadata statistics over occupied fragment slots (library intensity > 0).
pub fn fmeta_stats(fmeta: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let occupied: Vec<f32> = fmeta
        .chunks_exact(FMETA)
        .filter(|slot| slot[0] > 0.0)
        .flatten()
        .copied()
        .collect();
    column_stats(&occupied, FMETA, None)
}
