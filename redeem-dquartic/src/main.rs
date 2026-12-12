//! Converts a raw DIA run into a dquartic run store (Parquet), optionally timing window
//! assembly for a query list on the written store.

use std::collections::HashMap;
use std::path::PathBuf;
use std::time::Instant;

use anyhow::Result;
use clap::Parser;
use rayon::prelude::*;
use redeem_dquartic::extract::{extract, Params, Query, Run};

#[derive(Parser)]
#[command(about = "Convert a raw DIA run into a dquartic run store")]
struct Args {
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
    /// Optional TSV (precursor_id, mz, charge, rt in seconds): reload the store and time window
    /// assembly for these precursors.
    #[arg(long)]
    queries: Option<PathBuf>,
    /// Scans per assembled window (with --queries).
    #[arg(long, default_value_t = 32)]
    scans: usize,
}

fn secs(t: Instant) -> f64 {
    t.elapsed().as_secs_f64()
}

fn main() -> Result<()> {
    let a = Args::parse();
    let t = Instant::now();
    let mut run = Run::read(&a.raw)?;
    let n_ms2: usize = run.windows.iter().map(|w| w.scans.len()).sum();
    let (raw_peaks, raw_tic) = run.n_peaks();
    eprintln!(
        "read {} MS1 + {n_ms2} MS2 scans in {} windows, {raw_peaks} peaks ({:.1}s)",
        run.ms1.len(),
        run.windows.len(),
        secs(t)
    );

    let t = Instant::now();
    run.snap_tracks(a.ppm, a.min_points);
    let (kept, tic) = run.n_peaks();
    let meta = HashMap::from([
        ("source".to_string(), a.raw.display().to_string()),
        ("ppm".to_string(), a.ppm.to_string()),
        ("min_points".to_string(), a.min_points.to_string()),
    ]);
    run.write(&a.out, meta)?;
    let mb = std::fs::metadata(&a.out)?.len() as f64 / 1e6;
    eprintln!(
        "kept {kept} peaks ({:.1}%, {:.1}% of intensity), wrote {mb:.1} MB ({:.2} B/peak) ({:.1}s)",
        100.0 * kept as f64 / raw_peaks.max(1) as f64,
        100.0 * tic / raw_tic.max(f64::MIN_POSITIVE),
        mb * 1e6 / kept.max(1) as f64,
        secs(t)
    );

    let Some(path) = a.queries else { return Ok(()) };
    let t = Instant::now();
    let run = Run::load(&a.out)?;
    eprintln!("reloaded store ({:.1}s)", secs(t));
    let queries: Vec<Query> = csv::ReaderBuilder::new()
        .delimiter(b'\t')
        .from_path(&path)?
        .deserialize()
        .collect::<Result<_, _>>()?;
    let p = Params { scans: a.scans, ppm: 0.0, min_points: 3 };
    let t = Instant::now();
    let (n, n1, n2) = queries
        .par_iter()
        .filter_map(|q| extract(&run, q, &p))
        .map(|r| (1usize, r.ms1.mz.len(), r.ms2.mz.len()))
        .reduce(|| (0, 0, 0), |x, y| (x.0 + y.0, x.1 + y.1, x.2 + y.2));
    let d = n.max(1) as f64;
    eprintln!(
        "assembled {n}/{} windows (T={}), mean {:.0} MS1 / {:.0} MS2 tracks, {:.0} windows/s",
        queries.len(),
        a.scans,
        n1 as f64 / d,
        n2 as f64 / d,
        n as f64 / secs(t)
    );
    Ok(())
}
