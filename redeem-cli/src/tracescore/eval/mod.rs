//! `redeem tracescore eval`: write per-window predictions (`<stem>.pred.f32`) for evaluation.

use anyhow::Result;
use clap::ArgMatches;
use redeem_tracescore::data::read_manifest;
use std::path::PathBuf;

pub fn run(m: &ArgMatches) -> Result<()> {
    let model_dir = m.get_one::<PathBuf>("model").expect("required");
    let out = m.get_one::<PathBuf>("out").expect("required");
    let device = redeem_tracescore::model::device();
    let (model, _) = redeem_tracescore::checkpoint::load(model_dir, &device)?;
    for p in m.get_many::<PathBuf>("manifest").into_iter().flatten() {
        redeem_tracescore::train::eval::predict(&model, &read_manifest(p)?, out, 4096, &device)?;
    }
    Ok(())
}
