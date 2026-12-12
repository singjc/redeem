//! `redeem tracescore export`: write the OpenDIA ONNX graph of a checkpoint.

use anyhow::Result;
use clap::ArgMatches;
use std::path::PathBuf;

pub fn run(m: &ArgMatches) -> Result<()> {
    let model_dir = m.get_one::<PathBuf>("model").expect("required");
    let out = m.get_one::<PathBuf>("out").expect("required");
    redeem_tracescore::export::export(model_dir, out)?;
    log::info!("wrote {}", out.display());
    Ok(())
}
