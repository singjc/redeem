//! Predicted fragment spectra ("library") for library-guided deconvolution.
//!
//! `dquartic library` predicts the MS2 spectrum of every query peptide with a redeem
//! foundation checkpoint and writes `precursor_id, mz list<f32>, int list<f32>` (Parquet,
//! intensities scaled to max 1). Training and deconvolution can read it with `--library`; each
//! MS2 track then sees the predicted intensity of the fragment it matches (if any).
//!
//! Precursor ids are OpenDIA/OpenSWATH style, `PEPT(UniMod:4)IDE/2` (residue modifications only).

use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{bail, Context, Result};
use arrow::array::{ArrayRef, AsArray, StringArray};
use arrow::datatypes::{DataType, Field, Float32Type, Schema};
use arrow::record_batch::RecordBatch;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::arrow::ArrowWriter;
use parquet::basic::{Compression, ZstdLevel};
use parquet::file::properties::WriterProperties;
use redeem_properties::foundation::FoundationModel;
use redeem_properties::models::model_interface::{
    PredictionInput, PredictionModel, PredictionModification, PredictionModificationSite,
};

use crate::extract::{item, list};
use crate::window::Query;

const PROTON: f64 = 1.007_276_466_812;
const H2O: f64 = 18.010_564_683_7;
const NH3: f64 = 17.026_549_101_5;

/// Predicted fragments per precursor id: `(mz, relative intensity)`, sorted by m/z.
pub type Library = HashMap<String, Vec<(f32, f32)>>;

#[derive(clap::Args, Debug)]
pub struct LibraryArgs {
    /// TSV with columns precursor_id, mz, charge, rt.
    #[arg(long)]
    pub queries: PathBuf,
    /// Foundation checkpoint directory (metadata + model.safetensors), e.g. `.../best_forward`.
    #[arg(long)]
    pub checkpoint: PathBuf,
    #[arg(long)]
    pub out: PathBuf,
    /// Instrument name passed to the model (unknown names use the unknown-instrument token).
    #[arg(long, default_value = "Orbitrap Astral")]
    pub instrument: String,
    #[arg(long)]
    pub nce: Option<f32>,
    /// Drop predicted fragments below this fraction of the most intense one.
    #[arg(long, default_value_t = 0.01)]
    pub min_rel: f32,
    #[arg(long, default_value_t = 256)]
    pub batch: usize,
    /// "cpu" or a CUDA ordinal.
    #[arg(long, default_value = "0")]
    pub device: String,
}

fn residue_mass(r: char) -> Option<f64> {
    Some(match r {
        'G' => 57.021_463_72,
        'A' => 71.037_113_78,
        'S' => 87.032_028_40,
        'P' => 97.052_763_85,
        'V' => 99.068_413_91,
        'T' => 101.047_678_47,
        'C' => 103.009_184_78,
        'L' | 'I' => 113.084_063_98,
        'N' => 114.042_927_44,
        'D' => 115.026_943_02,
        'Q' => 128.058_577_51,
        'K' => 128.094_963_01,
        'E' => 129.042_593_09,
        'M' => 131.040_484_91,
        'H' => 137.058_911_86,
        'F' => 147.068_413_91,
        'R' => 156.101_111_02,
        'Y' => 163.063_328_53,
        'W' => 186.079_312_95,
        _ => return None,
    })
}

fn unimod_mass(id: u32) -> Option<f64> {
    Some(match id {
        1 => 42.010_565,
        4 => 57.021_464,
        7 => 0.984_016,
        21 => 79.966_331,
        35 => 15.994_915,
        _ => return None,
    })
}

/// `PEPT(UniMod:4)IDE/2` -> (sequence, per-residue modification (unimod id, mass), charge).
pub fn parse_precursor(id: &str) -> Result<(String, Vec<Option<(u32, f64)>>, i32)> {
    let (pep, z) = id.rsplit_once('/').context("precursor id without /charge")?;
    let (mut seq, mut mods) = (String::new(), Vec::new());
    let mut chars = pep.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '(' {
            let tag: String = chars.by_ref().take_while(|&c| c != ')').collect();
            let unimod: u32 = tag.strip_prefix("UniMod:").context("modification tag")?.parse()?;
            let mass = unimod_mass(unimod).with_context(|| format!("unsupported UniMod:{unimod}"))?;
            let Some(last) = mods.last_mut() else { bail!("N-terminal modification in {id}") };
            *last = Some((unimod, mass));
        } else {
            residue_mass(c).with_context(|| format!("residue {c} in {id}"))?;
            seq.push(c);
            mods.push(None);
        }
    }
    Ok((seq, mods, z.parse()?))
}

/// Fragment m/z for `[cleavage][channel]` in the foundation channel order
/// `[b+, b++, y+, y++, b-H2O, y-H2O, b-NH3, y-NH3]`; cleavage `c` gives b(c+1) and y(L-c-1).
pub fn fragment_mz(seq: &str, mods: &[Option<(u32, f64)>]) -> Vec<[f64; 8]> {
    let res: Vec<f64> = seq
        .chars()
        .zip(mods)
        .map(|(c, m)| residue_mass(c).unwrap_or(0.0) + m.map_or(0.0, |m| m.1))
        .collect();
    let total: f64 = res.iter().sum();
    let mut b = 0.0;
    (0..res.len().saturating_sub(1))
        .map(|c| {
            b += res[c];
            let y = total - b + H2O;
            [
                b + PROTON,
                (b + 2.0 * PROTON) / 2.0,
                y + PROTON,
                (y + 2.0 * PROTON) / 2.0,
                b - H2O + PROTON,
                y - H2O + PROTON,
                b - NH3 + PROTON,
                y - NH3 + PROTON,
            ]
        })
        .collect()
}

enum DeviceKind {
    Cpu,
    Cuda,
}

pub fn build(a: &LibraryArgs) -> Result<()> {
    let t0 = Instant::now();
    let (device, device_kind) = if a.device == "cpu" {
        (candle_core::Device::Cpu, DeviceKind::Cpu)
    } else {
        (candle_core::Device::new_cuda(a.device.parse()?)?, DeviceKind::Cuda)
    };
    let model = FoundationModel::load(&a.checkpoint, device)
        .with_context(|| format!("load {}", a.checkpoint.display()))?;
    let queries: Vec<Query> = csv::ReaderBuilder::new()
        .delimiter(b'\t')
        .from_path(&a.queries)?
        .deserialize()
        .collect::<Result<_, _>>()?;
    let mut ids: Vec<&str> = queries.iter().map(|q| q.precursor_id.as_str()).collect();
    ids.sort_unstable();
    ids.dedup();

    let mut parsed = Vec::new();
    for id in ids {
        match parse_precursor(id) {
            Ok(p) => parsed.push((id, p)),
            Err(e) => eprintln!("skip {id}: {e:#}"),
        }
    }
    // CPU: 4 batches in parallel (one batch alone keeps only ~5 cores busy).
    // CUDA: sequential, one stream.
    let done = std::sync::atomic::AtomicUsize::new(0);
    let predict = |chunk: &[(&str, (String, Vec<Option<(u32, f64)>>, i32))]| -> Result<Vec<_>> {
        let inputs: Vec<PredictionInput> = chunk
            .iter()
            .map(|(_, (seq, mods, z))| PredictionInput {
                sequence: seq.clone(),
                modifications: mods
                    .iter()
                    .enumerate()
                    .filter_map(|(i, m)| {
                        m.map(|(unimod, mass)| PredictionModification {
                            site: PredictionModificationSite::Residue(i),
                            mass_delta: mass as f32,
                            unimod_id: Some(unimod),
                        })
                    })
                    .collect(),
                charge: Some(*z),
                precursor_mz: None,
                nce: a.nce,
                instrument_id: None,
                instrument_name: Some(a.instrument.clone()),
            })
            .collect();
        let outputs = model.predict_batch(&inputs)?;
        let k = done.fetch_add(chunk.len(), std::sync::atomic::Ordering::Relaxed) + chunk.len();
        if (k / chunk.len().max(1)) % 50 == 0 {
            eprintln!("predicted {k}/{} ({:.0}s)", parsed.len(), t0.elapsed().as_secs_f64());
        }
        Ok(outputs)
    };
    let outputs: Vec<_> = if matches!(device_kind, DeviceKind::Cpu) {
        use rayon::prelude::*;
        // A few batches in flight: each one already multithreads its matmuls.
        let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build()?;
        pool.install(|| parsed.par_chunks(a.batch).map(predict).collect::<Result<Vec<_>>>())?
    } else {
        parsed.chunks(a.batch).map(predict).collect::<Result<Vec<_>>>()?
    };
    let (mut out_id, mut out_mz, mut out_int) = (Vec::new(), Vec::new(), Vec::new());
    for (chunk, outputs) in parsed.chunks(a.batch).zip(outputs) {
        for ((id, (seq, mods, _)), out) in chunk.iter().zip(outputs) {
            let Some(ms2) = out.ms2 else { continue };
            let mzs = fragment_mz(seq, mods);
            let max = ms2.iter().flatten().copied().fold(0f32, f32::max);
            if max <= 0.0 {
                continue;
            }
            let mut peaks: Vec<(f32, f32)> = mzs
                .iter()
                .zip(&ms2)
                .flat_map(|(m, i)| m.iter().zip(i).map(|(&m, &i)| (m as f32, i / max)))
                .filter(|&(_, i)| i >= a.min_rel)
                .collect();
            peaks.sort_unstable_by(|x, y| x.0.total_cmp(&y.0));
            out_id.push(id.to_string());
            out_mz.push(peaks.iter().map(|p| p.0).collect::<Vec<f32>>());
            out_int.push(peaks.iter().map(|p| p.1).collect::<Vec<f32>>());
        }
    }

    let schema = Arc::new(Schema::new(vec![
        Field::new("precursor_id", DataType::Utf8, false),
        Field::new("mz", DataType::List(item::<Float32Type>()), false),
        Field::new("int", DataType::List(item::<Float32Type>()), false),
    ]));
    let n = out_id.len();
    let cols: Vec<ArrayRef> = vec![
        Arc::new(StringArray::from(out_id)),
        list::<Float32Type>(&out_mz),
        list::<Float32Type>(&out_int),
    ];
    let props = WriterProperties::builder().set_compression(Compression::ZSTD(ZstdLevel::try_new(3)?)).build();
    let mut w = ArrowWriter::try_new(File::create(&a.out)?, schema.clone(), Some(props))?;
    w.write(&RecordBatch::try_new(schema, cols)?)?;
    w.close()?;
    let peaks: usize = out_mz.iter().map(Vec::len).sum();
    eprintln!(
        "library: {n} precursors, {:.1} fragments each, {:.1}s -> {}",
        peaks as f64 / n.max(1) as f64,
        t0.elapsed().as_secs_f64(),
        a.out.display()
    );
    Ok(())
}

pub fn load(path: &Path) -> Result<Library> {
    let mut lib = Library::new();
    for batch in ParquetRecordBatchReaderBuilder::try_new(File::open(path)?)?.build()? {
        let batch = batch?;
        let ids = batch.column(0).as_string::<i32>();
        let (mz, int) = (batch.column(1).as_list::<i32>(), batch.column(2).as_list::<i32>());
        for r in 0..batch.num_rows() {
            let m = mz.value(r);
            let i = int.value(r);
            let (m, i) = (m.as_primitive::<Float32Type>(), i.as_primitive::<Float32Type>());
            lib.insert(ids.value(r).to_string(), m.values().iter().copied().zip(i.values().iter().copied()).collect());
        }
    }
    Ok(lib)
}

/// Predicted intensity of the library fragment closest to `mz` within `ppm`, else 0.
pub fn matched(peaks: &[(f32, f32)], mz: f32, ppm: f32) -> f32 {
    let tol = mz * ppm * 1e-6;
    let i = peaks.partition_point(|p| p.0 < mz - tol);
    peaks[i..].iter().take_while(|p| p.0 <= mz + tol).map(|p| p.1).fold(0.0, f32::max)
}

/// Cosine `[track]` of each row of `rows` (`[track, cycle]`, T cycles) to the summed rows of the
/// library-matched tracks (`is_lib`); None if those carry no signal.
fn library_coelution(rows: &[f32], t: usize, is_lib: &[bool]) -> Option<Vec<f32>> {
    let mut reference = vec![0f32; t];
    for (row, _) in rows.chunks(t).zip(is_lib).filter(|(_, &l)| l) {
        reference.iter_mut().zip(row).for_each(|(r, x)| *r += x);
    }
    let norm = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>().sqrt();
    let rn = norm(&reference);
    (rn > 0.0).then(|| {
        rows.chunks(t)
            .map(|row| row.iter().zip(&reference).map(|(a, b)| a * b).sum::<f32>() / (norm(row) * rn).max(1e-12))
            .collect()
    })
}

fn library_tracks(s: &crate::window::Sample) -> Vec<bool> {
    s.ms2.mz.iter().map(|&m| matched(&s.library, m, 20.0) > 0.0).collect()
}

/// Narrows a pair target to the peptide: the narrow window holds other co-isolated ions and
/// background too (the peptide's top fragments are ~8 % of its intensity). The reference XIC is
/// the summed own-window signal of library-matched tracks; tracks whose own-window XIC has cosine
/// below `min_cos` to it get target 0. Returns false (drop the sample) unless at least 4 matched
/// tracks co-elute with the reference, i.e. the peptide is actually there at the query RT.
pub fn peptide_target(s: &mut crate::window::Sample, min_cos: f32) -> bool {
    let own: Vec<f32> = s.ms2.int.iter().zip(&s.ms2_target).map(|(i, y)| i * y).collect();
    let is_lib = library_tracks(s);
    let Some(cos) = library_coelution(&own, s.rt.len(), &is_lib) else { return false };
    for (target, &c) in s.ms2_target.chunks_mut(s.rt.len()).zip(&cos) {
        if c < min_cos {
            target.fill(0.0);
        }
    }
    cos.iter().zip(&is_lib).filter(|(&c, &l)| l && c >= min_cos).count() >= 4
}

/// Library-matched MS2 tracks of the window as acquired that co-elute (cosine >= `min_cos`) with
/// their summed XIC: the inference-time presence check (no narrow-window data needed).
pub fn coeluting_fragments(s: &crate::window::Sample, min_cos: f32) -> usize {
    let is_lib = library_tracks(s);
    library_coelution(&s.ms2.int, s.rt.len(), &is_lib)
        .map_or(0, |cos| cos.iter().zip(&is_lib).filter(|(&c, &l)| l && c >= min_cos).count())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_and_fragments() {
        let (seq, mods, z) = parse_precursor("PEC(UniMod:4)K/2").unwrap();
        assert_eq!((seq.as_str(), z), ("PECK", 2));
        assert_eq!(mods[2].unwrap().0, 4);
        let f = fragment_mz(&seq, &mods);
        assert_eq!(f.len(), 3);
        // b1 of P = 97.05276 + proton; y1 of K = 128.09496 + H2O + proton.
        assert!((f[0][0] - 98.060_04).abs() < 1e-3);
        assert!((f[2][2] - 147.112_80).abs() < 1e-3);
        // b + y (1+) = precursor neutral mass + 2 protons.
        let m: f64 = seq.chars().zip(&mods).map(|(c, m)| residue_mass(c).unwrap() + m.map_or(0.0, |m| m.1)).sum::<f64>() + H2O;
        assert!((f[1][0] + f[1][2] - (m + 2.0 * PROTON)).abs() < 1e-6);
        assert_eq!(matched(&[(100.0, 0.5), (200.0, 1.0)], 200.001, 20.0), 1.0);
        assert_eq!(matched(&[(100.0, 0.5)], 101.0, 20.0), 0.0);
    }
}
