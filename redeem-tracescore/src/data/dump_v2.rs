//! Readers for the compact v2 trace dumps written by OpenDIA (`OPENDIA_DEV_TRACEDUMP`).
//!
//! One run and pass is a set of files with a common stem: `frag.f16 [n,12,32,8]`,
//! `ms1.f16 [n,3,32]`, `fmeta.f32 [n,12,5]`, `scalars.f32 [n,K]`, `labels.tsv` (row k of every
//! tensor file is data row k) and `v2.json` (`layout: "compact"`, scalar names, run descriptors).

use anyhow::{bail, Context, Result};
use half::f16;
use memmap2::Mmap;
use serde::Deserialize;
use std::fs::File;
use std::path::Path;

use crate::{FMETA_SIZE, FRAG_SIZE, MS1_SIZE};

#[derive(Debug, Deserialize)]
struct RunMeta {
    names: Vec<String>,
    values: Vec<f32>,
}

#[derive(Debug, Deserialize)]
struct DumpMeta {
    #[serde(default)]
    layout: String,
    n: usize,
    scalars: Vec<String>,
    run: Option<RunMeta>,
}

/// One memory-mapped run and pass.
pub struct RunDump {
    pub stem: String,
    pub n: usize,
    pub scalar_names: Vec<String>,
    pub run_names: Vec<String>,
    /// Run descriptors (one value per name, the same for every row).
    pub run: Vec<f32>,
    frag: Mmap,
    ms1: Mmap,
    fmeta: Mmap,
    scalars: Mmap,
    /// Scalar columns stored in the dump (the first `dump_k` of `scalar_names`).
    dump_k: usize,
    /// Extra scalar columns from the labels TSV, `[n, scalar_names.len() - dump_k]`.
    extra: Vec<f32>,
}

fn map(path: &str, expected: usize) -> Result<Mmap> {
    let file = File::open(path).with_context(|| format!("open {path}"))?;
    // SAFETY: the dumps are written once and only read afterwards.
    let mmap = unsafe { Mmap::map(&file) }.with_context(|| format!("map {path}"))?;
    if mmap.len() != expected {
        bail!("{path}: {} bytes, expected {expected}", mmap.len());
    }
    Ok(mmap)
}

/// Maps a file whose size must be one of `sizes`.
fn map_any(path: &str, sizes: &[usize]) -> Result<Mmap> {
    let file = File::open(path).with_context(|| format!("open {path}"))?;
    // SAFETY: the dumps are written once and only read afterwards.
    let mmap = unsafe { Mmap::map(&file) }.with_context(|| format!("map {path}"))?;
    if !sizes.contains(&mmap.len()) {
        bail!("{path}: {} bytes, expected one of {sizes:?}", mmap.len());
    }
    Ok(mmap)
}

/// Largest valid log1p trace intensity (e^30 ions is far above any detector range).
pub const MAX_LOG1P: f32 = 30.0;

/// Replaces NaN and infinities with 0 (the same rule OpenDIA applies before inference).
#[inline]
pub fn finite(x: f32) -> f32 {
    if x.is_finite() {
        x
    } else {
        0.0
    }
}

impl RunDump {
    /// Opens `<stem>.v2.json` and the tensor files next to it.
    pub fn open(stem: &str) -> Result<Self> {
        let meta_path = format!("{stem}.v2.json");
        let meta: DumpMeta = serde_json::from_reader(
            File::open(&meta_path).with_context(|| format!("open {meta_path}"))?,
        )
        .with_context(|| format!("parse {meta_path}"))?;
        if meta.layout != "compact" {
            bail!(
                "{meta_path}: layout {:?}, expected \"compact\"",
                meta.layout
            );
        }
        let n = meta.n;
        let k = meta.scalars.len();
        let (run_names, run) = match meta.run {
            Some(r) if r.names.len() == r.values.len() => (r.names, r.values),
            Some(_) => bail!("{meta_path}: run names and values differ in length"),
            // Early dumps have no run descriptors: use OpenDIA's names with zeros. The columns are
            // then constant in training and get an inverse SD of 0, so the model ignores them.
            None => (
                crate::RUN_DESCRIPTORS
                    .iter()
                    .map(|s| s.to_string())
                    .collect(),
                vec![0.0; crate::RUN_DESCRIPTORS.len()],
            ),
        };
        Ok(Self {
            stem: stem.to_string(),
            n,
            scalar_names: meta.scalars,
            run_names,
            run,
            frag: map(&format!("{stem}.frag.f16"), n * FRAG_SIZE * 2)?,
            ms1: map_any(
                &format!("{stem}.ms1.f16"),
                &[n * MS1_SIZE * 2, n * MS1_SIZE * 4],
            )?,
            fmeta: map(&format!("{stem}.fmeta.f32"), n * FMETA_SIZE * 4)?,
            scalars: map(&format!("{stem}.scalars.f32"), n * k * 4)?,
            dump_k: k,
            extra: Vec::new(),
        })
    }

    /// Appends columns of a labels TSV (indexed by its `row` column) as extra scalars, for
    /// example the OpenDIA `network_score`. Rows the TSV does not cover get 0.
    pub fn attach_columns(&mut self, labels: &Path, names: &[String]) -> Result<()> {
        if names.is_empty() {
            return Ok(());
        }
        let (mut reader, headers) = tsv(labels)?;
        let c_row = column(&headers, labels, "row")?;
        let cols = names
            .iter()
            .map(|n| column(&headers, labels, n))
            .collect::<Result<Vec<_>>>()?;
        let e = names.len();
        let mut extra = vec![0.0f32; self.n * e];
        for record in reader.records() {
            let r = record?;
            let row: usize = r[c_row].parse()?;
            if row >= self.n {
                bail!("{}: row {row} beyond {} dump rows", labels.display(), self.n);
            }
            for (j, &c) in cols.iter().enumerate() {
                extra[row * e + j] = finite(r[c].trim().parse().unwrap_or(0.0));
            }
        }
        self.scalar_names.truncate(self.dump_k);
        self.scalar_names.extend(names.iter().cloned());
        self.extra = extra;
        Ok(())
    }

    pub fn scalars(&self) -> usize {
        self.scalar_names.len()
    }

    /// Trace values are log1p intensities. Values outside [0, MAX_LOG1P] are invalid (early dumps
    /// hold some uninitialised MS1 bins) and become 0.
    fn f16_row(bytes: &[u8], row: usize, width: usize, out: &mut [f32]) {
        let src = &bytes[row * width * 2..(row + 1) * width * 2];
        for (o, c) in out.iter_mut().zip(src.chunks_exact(2)) {
            let v = f16::from_le_bytes([c[0], c[1]]).to_f32();
            *o = if (0.0..=MAX_LOG1P).contains(&v) {
                v
            } else {
                0.0
            };
        }
    }

    fn f32_row(bytes: &[u8], row: usize, width: usize, out: &mut [f32]) {
        let src = &bytes[row * width * 4..(row + 1) * width * 4];
        for (o, c) in out.iter_mut().zip(src.chunks_exact(4)) {
            *o = finite(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
        }
    }

    pub fn frag_row(&self, row: usize, out: &mut [f32]) {
        Self::f16_row(&self.frag, row, FRAG_SIZE, out);
    }

    pub fn ms1_row(&self, row: usize, out: &mut [f32]) {
        // OpenDIA writes `ms1.f16` with float32 values (v2e). The file size tells the type.
        if self.ms1.len() == self.n * MS1_SIZE * 4 {
            Self::f32_row(&self.ms1, row, MS1_SIZE, out);
            for v in out.iter_mut() {
                if !(0.0..=MAX_LOG1P).contains(v) {
                    *v = 0.0;
                }
            }
        } else {
            Self::f16_row(&self.ms1, row, MS1_SIZE, out);
        }
    }

    pub fn fmeta_row(&self, row: usize, out: &mut [f32]) {
        Self::f32_row(&self.fmeta, row, FMETA_SIZE, out);
    }

    pub fn scalars_row(&self, row: usize, out: &mut [f32]) {
        let (k, e) = (self.dump_k, self.scalars() - self.dump_k);
        Self::f32_row(&self.scalars, row, k, &mut out[..k]);
        out[k..].copy_from_slice(&self.extra[row * e..(row + 1) * e]);
    }
}

/// One row of a training labels TSV.
#[derive(Debug, Clone, Copy)]
pub struct LabelRow {
    pub row: u32,
    /// 1 positive, 0 negative, -1 uncertain.
    pub label: i8,
    /// Target-decoy pair key.
    pub group: u64,
    /// Decoy window (false when the labels have no `decoy` column).
    pub decoy: bool,
    /// Precursor (bag) key (0 when the labels have no `precursor_id` column).
    pub precursor: u64,
}

fn tsv(path: &Path) -> Result<(csv::Reader<File>, csv::StringRecord)> {
    let mut reader = csv::ReaderBuilder::new()
        .delimiter(b'\t')
        .from_path(path)
        .with_context(|| format!("open {}", path.display()))?;
    let headers = reader.headers()?.clone();
    Ok((reader, headers))
}

fn column(headers: &csv::StringRecord, path: &Path, name: &str) -> Result<usize> {
    headers
        .iter()
        .position(|h| h == name)
        .with_context(|| format!("{}: no column {name}", path.display()))
}

/// Window labels for training, row-aligned with a dump (`row`, `label`, `group` and optional
/// `decoy` and `precursor_id` columns).
///
/// `label` is 1 (consensus window), 0 (decoy, wrong peak of a consensus target, or a target no
/// engine reports) or -1 (uncertain, not trained on). `group` is the target-decoy pair key.
pub fn read_train_labels(path: &Path) -> Result<Vec<LabelRow>> {
    let (mut reader, headers) = tsv(path)?;
    let col = |name| column(&headers, path, name);
    let (c_row, c_label, c_group) = (col("row")?, col("label")?, col("group")?);
    let (c_decoy, c_prec) = (col("decoy").ok(), col("precursor_id").ok());
    let mut out = Vec::new();
    for record in reader.records() {
        let r = record?;
        out.push(LabelRow {
            row: r[c_row].parse()?,
            label: r[c_label].parse()?,
            group: r[c_group].parse()?,
            decoy: c_decoy.is_some_and(|c| r[c].trim() == "1"),
            precursor: match c_prec {
                Some(c) => r[c].trim().parse()?,
                None => 0,
            },
        });
    }
    Ok(out)
}
