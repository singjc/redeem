//! Percolator-compatible command line over `redeem_scoring::run`, for comparing with
//! `andes rescore` or Percolator on real PINs:
//!
//! ```sh
//! cargo run --release -p redeem-scoring --example percolate -- <memory-gb> <temp-dir> \
//!     --seed 42 -Y --results-psms t.psms --decoy-results-psms d.psms --weights w.txt run.pin
//! ```
//!
//! `<memory-gb>` caps the engine like `andes rescore --rescore-memory-gb`; rows spill to
//! `<temp-dir>` beyond it.

use redeem_scoring::{run, MemLimit, Sizing};

fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let usage = "usage: percolate <memory-gb> <temp-dir> <percolator args...> <pin>";
    let gb: u64 = args.next().ok_or(usage)?.parse().map_err(|_| usage)?;
    let spill_dir = std::path::PathBuf::from(args.next().ok_or(usage)?);
    std::fs::create_dir_all(&spill_dir).map_err(|e| e.to_string())?;
    let limit = MemLimit {
        bytes: gb << 30,
        spill_dir,
        sizing: Sizing::Cap,
    };
    run(&args.collect::<Vec<_>>(), limit)
}
