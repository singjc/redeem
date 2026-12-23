//! dquartic: raw DIA run -> run store (`extract`), training pairs (`pairs`), model (`train`),
//! inference (`deconvolve`).

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::Result;
use candle_core::Device;
use clap::Parser;
use rayon::prelude::*;
use redeem_dquartic::batch::collate;
use redeem_dquartic::extract::Run;
use redeem_dquartic::window::{extract, pair, Params, Query, Sample};

#[derive(Parser)]
#[command(about = "Diffusion-based deconvolution of DIA MS/MS data")]
enum Cmd {
    /// Convert a raw DIA run into a run store.
    Extract {
        /// Raw run: mzML(.gz), Thermo .raw, Bruker .d or SCIEX .wiff.
        #[arg(long)]
        raw: PathBuf,
        /// Output Parquet run store.
        #[arg(long)]
        out: PathBuf,
        /// Maximum m/z width of one track, in ppm.
        #[arg(long, default_value_t = 20.0)]
        ppm: f64,
        /// Keep only peaks in runs of at least this many consecutive scans.
        #[arg(long, default_value_t = 2)]
        min_points: usize,
    },
    /// Build model inputs (and narrow-to-wide targets) from a store, collate them into candle
    /// batches and report target statistics and throughput.
    Pairs {
        #[arg(long)]
        store: PathBuf,
        /// TSV with columns precursor_id, mz, charge, rt (seconds).
        #[arg(long)]
        queries: PathBuf,
        /// Adjacent narrow windows summed into one virtual wide window; 0 = as acquired.
        #[arg(long, default_value_t = 8)]
        merge: usize,
        #[command(flatten)]
        opts: PairOpts,
    },
    /// Train the deconvolution model on narrow-to-wide pairs.
    Train(redeem_dquartic::train::TrainArgs),
    /// Train the joint candidate model: all candidates of a block compete for each MS2 value.
    TrainJoint(redeem_dquartic::train_joint::TrainJointArgs),
    /// Deconvolute precursors with a trained model (Parquet: MS2 spectrum and MS1 isotopes).
    Deconvolve(redeem_dquartic::deconvolve::DeconvolveArgs),
    /// Deconvolute all candidates of each window tile jointly with a `train-joint` model.
    DeconvolveJoint(redeem_dquartic::deconvolve_joint::DeconvolveJointArgs),
    /// Predict fragment spectra of the query peptides with a redeem foundation checkpoint.
    Library(redeem_dquartic::library::LibraryArgs),
}

#[derive(clap::Args)]
struct PairOpts {
    /// Cycles per window.
    #[arg(long, default_value_t = 32)]
    scans: usize,
    /// Tracks closer than this (ppm) are merged.
    #[arg(long, default_value_t = 10.0)]
    ppm: f64,
    /// Minimum non-zero cycles per track.
    #[arg(long, default_value_t = 3)]
    min_points: usize,
    #[arg(long, default_value_t = 64)]
    batch: usize,
    /// Tracks kept per sample (most intense).
    #[arg(long, default_value_t = 2048)]
    max_tracks: usize,
}

fn secs(t: Instant) -> f64 {
    t.elapsed().as_secs_f64()
}

fn main() -> Result<()> {
    match Cmd::parse() {
        Cmd::Extract { raw, out, ppm, min_points } => run_extract(&raw, &out, ppm, min_points),
        Cmd::Pairs { store, queries, merge, opts } => run_pairs(&store, &queries, merge, &opts),
        Cmd::Train(args) => redeem_dquartic::train::train(&args),
        Cmd::TrainJoint(args) => redeem_dquartic::train_joint::train_joint(&args),
        Cmd::Deconvolve(args) => redeem_dquartic::deconvolve::deconvolve(&args),
        Cmd::DeconvolveJoint(args) => redeem_dquartic::deconvolve_joint::deconvolve_joint(&args),
        Cmd::Library(args) => redeem_dquartic::library::build(&args),
    }
}

fn run_extract(raw: &Path, out: &Path, ppm: f64, min_points: usize) -> Result<()> {
    let t = Instant::now();
    let mut run = Run::read(raw)?;
    let n_ms2: usize = run.windows.iter().map(|w| w.scans.len()).sum();
    let (raw_peaks, raw_tic) = run.n_peaks();
    eprintln!(
        "read {} MS1 + {n_ms2} MS2 scans in {} windows, {raw_peaks} peaks ({:.1}s)",
        run.ms1.len(),
        run.windows.len(),
        secs(t)
    );
    let t = Instant::now();
    run.snap_tracks(ppm, min_points);
    let (kept, tic) = run.n_peaks();
    let meta = HashMap::from([
        ("source".to_string(), raw.display().to_string()),
        ("ppm".to_string(), ppm.to_string()),
        ("min_points".to_string(), min_points.to_string()),
    ]);
    run.write(out, meta)?;
    let mb = std::fs::metadata(out)?.len() as f64 / 1e6;
    eprintln!(
        "kept {kept} peaks ({:.1}%, {:.1}% of intensity), wrote {mb:.1} MB ({:.2} B/peak) ({:.1}s)",
        100.0 * kept as f64 / raw_peaks.max(1) as f64,
        100.0 * tic / raw_tic.max(f64::MIN_POSITIVE),
        mb * 1e6 / kept.max(1) as f64,
        secs(t)
    );
    Ok(())
}

fn run_pairs(store: &Path, queries: &Path, merge: usize, o: &PairOpts) -> Result<()> {
    let t = Instant::now();
    let run = Run::load(store)?;
    let queries: Vec<Query> = csv::ReaderBuilder::new()
        .delimiter(b'\t')
        .from_path(queries)?
        .deserialize()
        .collect::<Result<_, _>>()?;
    eprintln!("loaded store and {} queries ({:.1}s)", queries.len(), secs(t));

    let p = Params { scans: o.scans, ppm: o.ppm, min_points: o.min_points };
    let build = |q: &Query| if merge == 0 { extract(&run, q, &p) } else { pair(&run, q, &p, merge) };
    let t = Instant::now();
    // (samples, ms1 tracks, ms2 tracks, padded N, intensity, own intensity, mixed intensity)
    let mut s = (0usize, 0usize, 0usize, 0usize, 0f64, 0f64, 0f64);
    for (i, chunk) in queries.chunks(o.batch).enumerate() {
        let samples: Vec<Sample> = chunk.par_iter().filter_map(&build).collect();
        if samples.is_empty() {
            continue;
        }
        let b = collate(&samples, o.max_tracks, o.max_tracks, &Device::Cpu)?;
        if i == 0 {
            eprintln!(
                "batch 0: ms2 {:?}, target {:?}, ms1 {:?}, precursor {:?}",
                b.ms2.dims(),
                b.target.dims(),
                b.ms1.dims(),
                b.precursor.dims()
            );
        }
        s.0 += samples.len();
        s.3 += b.ms2.dims()[1] * samples.len();
        for x in &samples {
            s.1 += x.ms1.mz.len();
            s.2 += x.ms2.mz.len();
            for (&v, &share) in x.ms2.int.iter().zip(&x.ms2_target) {
                let v = v as f64;
                s.4 += v;
                s.5 += v * share as f64;
                if share > 0.01 && share < 0.99 {
                    s.6 += v;
                }
            }
        }
    }
    let n = s.0.max(1) as f64;
    eprintln!(
        "{} samples (merge={merge}, T={}): mean {:.0} MS1 / {:.0} MS2 tracks (padded {:.0}), \
         own share of MS2 intensity {:.1}%, mixed (1-99%) {:.1}%, {:.0} samples/s incl. collation",
        s.0,
        o.scans,
        s.1 as f64 / n,
        s.2 as f64 / n,
        s.3 as f64 / n,
        100.0 * s.5 / s.4.max(f64::MIN_POSITIVE),
        100.0 * s.6 / s.4.max(f64::MIN_POSITIVE),
        n / secs(t)
    );
    Ok(())
}
