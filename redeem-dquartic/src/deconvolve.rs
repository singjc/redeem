//! Inference: deconvolute precursors from a run store with a trained [`DeconvModel`].
//!
//! For every query the precursor's window is extracted as acquired (or as a narrow-to-wide
//! pair with `--merge`, to score against the narrow-window truth). The model predicts each MS2
//! value's share; the output keeps `I * share`, so no peak is invented. One Parquet row per
//! precursor: the deconvoluted MS2 spectrum (summed over cycles, plus the intensity-weighted
//! mean share per track) and the precursor's MS1 isotope traces (summed), with the time grid.
//! With `--merge`, the cosine of the deconvoluted and raw spectra to the narrow-window truth
//! is also reported.

use std::fs::File;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result};
use arrow::array::{ArrayRef, Float32Array, Float64Array, Int32Array, StringArray};
use arrow::datatypes::{DataType, Field, Float32Type, Schema};
use arrow::record_batch::RecordBatch;
use candle_core::{DType, Device};
use candle_nn::{ops::sigmoid, VarBuilder, VarMap};
use parquet::arrow::ArrowWriter;
use parquet::basic::{Compression, ZstdLevel};
use parquet::file::properties::WriterProperties;
use rayon::prelude::*;

use crate::batch::{collate, is_precursor_isotope};
use crate::extract::{item, list, Run};
use crate::export::{write_mgf, write_mzml, Pseudo};
use crate::library;
use crate::model::{DeconvModel, ModelConfig};
use crate::window::{extract, pair, Params, Query, Sample};

#[derive(clap::Args, Debug)]
pub struct DeconvolveArgs {
    #[arg(long)]
    pub store: PathBuf,
    /// TSV with columns precursor_id, mz, charge, rt (seconds).
    #[arg(long)]
    pub queries: PathBuf,
    /// Training output directory (config.json and the weights).
    #[arg(long)]
    pub model: PathBuf,
    /// Weights file inside `--model`.
    #[arg(long, default_value = "best.safetensors")]
    pub weights: String,
    /// Output Parquet.
    #[arg(long)]
    pub out: PathBuf,
    /// Baseline: skip the model and keep every peak of the window (share 1), e.g. to compare
    /// search results with and without deconvolution.
    #[arg(long)]
    pub raw: bool,
    /// Also write the pseudo-spectra as MGF (for Sage, andes, ...).
    #[arg(long)]
    pub mgf: Option<PathBuf>,
    /// Also write the pseudo-spectra as mzML.
    #[arg(long)]
    pub mzml: Option<PathBuf>,
    /// With --library: skip precursors with fewer library fragments co-eluting (cosine >= 0.8
    /// with their summed XIC) in the window; ~half of the Astral queries are absent at their RT.
    /// 4 matches the training filter; 0 keeps everything.
    #[arg(long, default_value_t = 0)]
    pub min_coeluting: usize,
    /// 0: windows as acquired. N: merge N narrow windows (evaluation against the narrow truth).
    #[arg(long, default_value_t = 0)]
    pub merge: usize,
    /// Own isolation range (Th, centred on the precursor) for windows as acquired.
    #[arg(long, default_value_t = 2.0)]
    pub own_width: f32,
    #[arg(long, default_value_t = 10.0)]
    pub ppm: f64,
    #[arg(long, default_value_t = 3)]
    pub min_points: usize,
    #[arg(long, default_value_t = 32)]
    pub batch: usize,
    #[arg(long, default_value_t = 2048)]
    pub max_tracks: usize,
    #[arg(long, default_value_t = 256)]
    pub max_ms1: usize,
    /// Drop deconvoluted MS2 peaks below this mean share.
    #[arg(long, default_value_t = 0.05)]
    pub min_share: f32,
    /// Predicted fragment library (required if the model was trained with one).
    #[arg(long)]
    pub library: Option<PathBuf>,
    /// Diffusion models: shares are the mean of this many samples; `ms2_share_sd` is their
    /// standard deviation per peak (0 for deterministic models).
    #[arg(long, default_value_t = 1)]
    pub samples: usize,
    /// Diffusion models: DDIM steps (default: as trained).
    #[arg(long)]
    pub steps: Option<usize>,
    /// Instrument-context key of the run (e.g. `Orbitrap Astral|hcd`) for models trained with
    /// an instrument vocabulary; unknown keys use the unknown context.
    #[arg(long, default_value = "unknown")]
    pub instrument: String,
    /// With --merge and --library: score against the peptide-specific target (see `train`).
    #[arg(long, requires = "library")]
    pub peptide_target: Option<f32>,
    /// "cpu" or a CUDA ordinal.
    #[arg(long, default_value = "0")]
    pub device: String,
}

/// Output rows, one per deconvoluted precursor.
#[derive(Default)]
pub(crate) struct Rows {
    pub id: Vec<String>,
    pub mz: Vec<f64>,
    pub charge: Vec<i32>,
    pub query_rt: Vec<f64>,
    pub rt: Vec<Vec<f32>>,
    pub ms2_mz: Vec<Vec<f32>>,
    pub ms2_int: Vec<Vec<f32>>,
    pub ms2_share: Vec<Vec<f32>>,
    pub ms2_share_sd: Vec<Vec<f32>>,
    pub ms1_mz: Vec<Vec<f32>>,
    pub ms1_int: Vec<Vec<f32>>,
    /// Joint model only: presence probability (written as a column when non-empty).
    pub presence: Vec<f32>,
}

fn cosine(a: &[f64], b: &[f64]) -> f64 {
    let dot: f64 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let d = a.iter().map(|x| x * x).sum::<f64>().sqrt() * b.iter().map(|x| x * x).sum::<f64>().sqrt();
    if d > 0.0 { dot / d } else { 0.0 }
}

pub fn deconvolve(a: &DeconvolveArgs) -> Result<()> {
    let dev = if a.device == "cpu" { Device::Cpu } else { Device::new_cuda(a.device.parse()?)? };
    let t0 = Instant::now();
    let mut cfg: ModelConfig = serde_json::from_slice(
        &std::fs::read(a.model.join("config.json")).context("model config.json")?,
    )?;
    if cfg.diffusion_steps > 0 {
        cfg.diffusion_steps = a.steps.unwrap_or(cfg.diffusion_steps);
    }
    let mut vm = VarMap::new();
    let model = DeconvModel::new(&cfg, VarBuilder::from_varmap(&vm, DType::F32, &dev))?;
    vm.load(a.model.join(&a.weights))?;
    let instrument = cfg.instrument_id(&a.instrument);
    if !cfg.instrument_keys.is_empty() {
        eprintln!("instrument context '{}' -> id {instrument}", a.instrument);
    }
    let run = Run::load(&a.store)?;
    let queries: Vec<Query> = csv::ReaderBuilder::new()
        .delimiter(b'\t')
        .from_path(&a.queries)?
        .deserialize()
        .collect::<Result<_, _>>()?;
    let p = Params { scans: cfg.scans, ppm: a.ppm, min_points: a.min_points };
    let half = a.own_width / 2.0;
    let lib = a.library.as_deref().map(library::load).transpose()?.unwrap_or_default();
    let build = |q: &Query| -> Option<Sample> {
        let mut s = if a.merge > 0 {
            pair(&run, q, &p, a.merge)?
        } else {
            let mut s = extract(&run, q, &p)?;
            (s.own_lo, s.own_hi) = (q.mz as f32 - half, q.mz as f32 + half);
            s
        };
        s.library = lib.get(&q.precursor_id).cloned().unwrap_or_default();
        s.instrument = instrument;
        if a.min_coeluting > 0 && library::coeluting_fragments(&s, 0.8) < a.min_coeluting {
            return None;
        }
        if let (true, Some(c)) = (a.merge > 0, a.peptide_target) {
            library::peptide_target(&mut s, c).then_some(())?;
        }
        Some(s)
    };

    let mut rows = Rows::default();
    let (mut cos, mut cos_raw, mut scored) = (0.0, 0.0, 0usize);
    for chunk in queries.chunks(a.batch) {
        let samples: Vec<Sample> = chunk.par_iter().filter_map(&build).filter(|s| !s.ms2.mz.is_empty()).collect();
        if samples.is_empty() {
            continue;
        }
        let b = collate(&samples, a.max_tracks, a.max_ms1, &Device::Cpu)?.to_device(&dev)?;
        let draws = if cfg.diffusion_steps > 0 { a.samples.max(1) } else { 1 };
        let draws: Vec<Vec<Vec<Vec<f32>>>> = if a.raw {
            vec![b.ms2.ones_like()?.to_vec3()?]
        } else {
            (0..draws).map(|_| sigmoid(&model.forward(&b)?)?.to_vec3()).collect::<candle_core::Result<_>>()?
        };
        let share: Vec<Vec<Vec<f32>>> = draws[0]
            .iter()
            .enumerate()
            .map(|(i, tr)| {
                (tr.iter().enumerate())
                    .map(|(k, cy)| (0..cy.len()).map(|c| draws.iter().map(|d| d[i][k][c]).sum::<f32>() / draws.len() as f32).collect())
                    .collect()
            })
            .collect();
        let x: Vec<Vec<Vec<f32>>> = b.ms2.to_vec3()?;
        let mz2: Vec<Vec<f32>> = b.ms2_mz.to_vec2()?;
        let target: Vec<Vec<Vec<f32>>> = b.target.to_vec3()?;
        for (i, s) in samples.iter().enumerate() {
            let n = s.ms2.mz.len().min(a.max_tracks);
            let (mut out_mz, mut out_int, mut out_share, mut out_sd) = (vec![], vec![], vec![], vec![]);
            let (mut pred, mut raw, mut own) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
            for k in 0..n {
                for c in 0..x[i][k].len() {
                    let v = x[i][k][c].exp_m1() as f64;
                    pred[k] += v * share[i][k][c] as f64;
                    raw[k] += v;
                    own[k] += v * target[i][k][c] as f64;
                }
                let mean = (pred[k] / raw[k].max(f64::MIN_POSITIVE)) as f32;
                if mean >= a.min_share && pred[k] > 0.0 {
                    out_mz.push(mz2[i][k]);
                    out_int.push(pred[k] as f32);
                    out_share.push(mean);
                    // Spread of the peak's share (intensity-weighted over cycles) across draws.
                    let per_draw: Vec<f64> = draws
                        .iter()
                        .map(|d| (0..x[i][k].len()).map(|c| x[i][k][c].exp_m1() as f64 * d[i][k][c] as f64).sum::<f64>() / raw[k].max(f64::MIN_POSITIVE))
                        .collect();
                    let mu = per_draw.iter().sum::<f64>() / per_draw.len() as f64;
                    out_sd.push((per_draw.iter().map(|v| (v - mu).powi(2)).sum::<f64>() / per_draw.len() as f64).sqrt() as f32);
                }
            }
            if a.merge > 0 {
                cos += cosine(&pred, &own);
                cos_raw += cosine(&raw, &own);
                scored += 1;
            }
            let t = s.rt.len();
            let iso: Vec<usize> = (0..s.ms1.mz.len()).filter(|&m| is_precursor_isotope(s, s.ms1.mz[m])).collect();
            rows.id.push(s.query.precursor_id.clone());
            rows.mz.push(s.query.mz);
            rows.charge.push(s.query.charge);
            rows.query_rt.push(s.query.rt);
            rows.rt.push(s.rt.clone());
            rows.ms2_mz.push(out_mz);
            rows.ms2_int.push(out_int);
            rows.ms2_share.push(out_share);
            rows.ms2_share_sd.push(out_sd);
            rows.ms1_mz.push(iso.iter().map(|&m| s.ms1.mz[m]).collect());
            rows.ms1_int.push(iso.iter().map(|&m| s.ms1.int[m * t..(m + 1) * t].iter().sum()).collect());
        }
    }

    write_outputs(&rows, &a.out, a.mgf.as_deref(), a.mzml.as_deref())?;
    eprintln!(
        "deconvoluted {} of {} precursors in {:.1}s -> {}",
        rows.mz.len(),
        queries.len(),
        t0.elapsed().as_secs_f64(),
        a.out.display()
    );
    if scored > 0 {
        eprintln!(
            "vs narrow-window truth (merge {}): cosine {:.3} (raw {:.3}) over {scored} precursors",
            a.merge,
            cos / scored as f64,
            cos_raw / scored as f64
        );
    }
    Ok(())
}

/// Writes `rows` as Parquet to `out`, and optionally as MGF / mzML pseudo-spectra.
pub(crate) fn write_outputs(rows: &Rows, out: &std::path::Path, mgf: Option<&std::path::Path>, mzml: Option<&std::path::Path>) -> Result<()> {
    let f32_list = |name: &str| Field::new(name, DataType::List(item::<Float32Type>()), false);
    let schema = Arc::new(Schema::new(vec![
        Field::new("precursor_id", DataType::Utf8, false),
        Field::new("mz", DataType::Float64, false),
        Field::new("charge", DataType::Int32, false),
        f32_list("rt"),
        f32_list("ms2_mz"),
        f32_list("ms2_int"),
        f32_list("ms2_share"),
        f32_list("ms2_share_sd"),
        f32_list("ms1_mz"),
        f32_list("ms1_int"),
    ]));
    let cols: Vec<ArrayRef> = vec![
        Arc::new(StringArray::from(rows.id.clone())),
        Arc::new(Float64Array::from(rows.mz.clone())),
        Arc::new(Int32Array::from(rows.charge.clone())),
        list::<Float32Type>(&rows.rt),
        list::<Float32Type>(&rows.ms2_mz),
        list::<Float32Type>(&rows.ms2_int),
        list::<Float32Type>(&rows.ms2_share),
        list::<Float32Type>(&rows.ms2_share_sd),
        list::<Float32Type>(&rows.ms1_mz),
        list::<Float32Type>(&rows.ms1_int),
    ];
    let (schema, cols) = if rows.presence.is_empty() {
        (schema, cols)
    } else {
        let mut fields: Vec<Field> = schema.fields().iter().map(|f| f.as_ref().clone()).collect();
        fields.push(Field::new("presence", DataType::Float32, false));
        let mut cols = cols;
        cols.push(Arc::new(Float32Array::from(rows.presence.clone())));
        (Arc::new(Schema::new(fields)), cols)
    };
    let pseudo = || -> Vec<Pseudo> {
        (0..rows.mz.len())
            .map(|i| {
                let mut peaks: Vec<(f32, f32)> = rows.ms2_mz[i].iter().copied().zip(rows.ms2_int[i].iter().copied()).collect();
                peaks.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
                Pseudo { id: &rows.id[i], mz: rows.mz[i], charge: rows.charge[i], rt: rows.query_rt[i], peaks }
            })
            .collect()
    };
    if let Some(p) = mgf {
        write_mgf(p, &pseudo())?;
    }
    if let Some(p) = mzml {
        write_mzml(p, &pseudo())?;
    }
    let props = WriterProperties::builder().set_compression(Compression::ZSTD(ZstdLevel::try_new(3)?)).build();
    let mut w = ArrowWriter::try_new(File::create(&out)?, schema.clone(), Some(props))?;
    w.write(&RecordBatch::try_new(schema, cols)?)?;
    w.close()?;
    Ok(())
}
