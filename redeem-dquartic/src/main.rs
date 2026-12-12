//! Extracts precursor-centred MS1/MS2 trace windows from a raw DIA run into Parquet.

use std::collections::HashMap;
use std::path::PathBuf;
use std::time::Instant;

use anyhow::{ensure, Result};
use clap::Parser;
use rayon::prelude::*;
use redeem_dquartic::extract::{extract, Params, Query, Row, Run, Writer, ROW_GROUP};

#[derive(Parser)]
#[command(about = "Extract precursor-centred MS1/MS2 trace windows from a raw DIA run")]
struct Args {
    /// Raw run: mzML(.gz), Thermo .raw, Bruker .d or SCIEX .wiff.
    #[arg(long)]
    raw: PathBuf,
    /// TSV with columns precursor_id, mz, charge, rt (seconds); other columns are ignored.
    #[arg(long)]
    queries: PathBuf,
    /// Output Parquet file.
    #[arg(long)]
    out: PathBuf,
    /// Scans per trace.
    #[arg(long, default_value_t = 32)]
    scans: usize,
    /// Maximum m/z width of one track, in ppm.
    #[arg(long, default_value_t = 20.0)]
    ppm: f64,
    /// Minimum non-zero scans per track.
    #[arg(long, default_value_t = 3)]
    min_points: usize,
}

fn main() -> Result<()> {
    let a = Args::parse();
    let t0 = Instant::now();
    let run = Run::read(&a.raw)?;
    ensure!(run.ms1.len() >= a.scans, "run has {} MS1 scans, fewer than --scans", run.ms1.len());
    let n_ms2: usize = run.windows.iter().map(|w| w.scans.len()).sum();
    eprintln!(
        "read {} MS1 scans, {n_ms2} MS2 scans in {} windows ({:.1}s)",
        run.ms1.len(),
        run.windows.len(),
        t0.elapsed().as_secs_f64()
    );

    let queries: Vec<Query> = csv::ReaderBuilder::new()
        .delimiter(b'\t')
        .from_path(&a.queries)?
        .deserialize()
        .collect::<Result<_, _>>()?;
    let p = Params { scans: a.scans, ppm: a.ppm, min_points: a.min_points };
    let meta = HashMap::from([
        ("source".to_string(), a.raw.display().to_string()),
        ("scans".to_string(), a.scans.to_string()),
        ("ppm".to_string(), a.ppm.to_string()),
        ("min_points".to_string(), a.min_points.to_string()),
    ]);

    let t1 = Instant::now();
    let mut w = Writer::create(&a.out, meta)?;
    let (mut n, mut n1, mut n2) = (0, 0, 0);
    for chunk in queries.chunks(ROW_GROUP) {
        let rows: Vec<Row> = chunk.par_iter().filter_map(|q| extract(&run, q, &p)).collect();
        n += rows.len();
        n1 += rows.iter().map(|r| r.ms1.mz.len()).sum::<usize>();
        n2 += rows.iter().map(|r| r.ms2.mz.len()).sum::<usize>();
        w.write(&rows)?;
    }
    w.close()?;
    let mb = std::fs::metadata(&a.out)?.len() as f64 / 1e6;
    eprintln!(
        "wrote {n}/{} queries, mean {:.0} MS1 / {:.0} MS2 tracks, {mb:.1} MB ({:.1} KB/query) in {:.1}s",
        queries.len(),
        n1 as f64 / n.max(1) as f64,
        n2 as f64 / n.max(1) as f64,
        mb * 1e3 / n.max(1) as f64,
        t1.elapsed().as_secs_f64()
    );
    Ok(())
}
