//! `redeem tracescore train`: train on consensus-labelled trace dumps.

use anyhow::Result;
use clap::ArgMatches;
use redeem_tracescore::config::TrainConfig;
use redeem_tracescore::data::read_manifest;
use std::path::PathBuf;

pub fn run(m: &ArgMatches) -> Result<()> {
    let mut entries = Vec::new();
    for p in m.get_many::<PathBuf>("manifest").into_iter().flatten() {
        entries.extend(read_manifest(p)?);
    }
    let mut tc = TrainConfig::default();
    if let Some(&v) = m.get_one::<usize>("epochs") {
        tc.epochs = v;
    }
    if let Some(&v) = m.get_one::<usize>("batch") {
        tc.batch = v;
    }
    if let Some(&v) = m.get_one::<f64>("lr") {
        tc.learning_rate = v;
    }
    if let Some(&v) = m.get_one::<u64>("seed") {
        tc.seed = v;
    }
    if let Some(a) = m.get_one::<String>("arch") {
        tc.arch = a.clone();
    }
    tc.drop_scalars = m.get_many::<String>("drop_scalar").into_iter().flatten().cloned().collect();
    tc.extra_scalars = m.get_many::<String>("extra_scalar").into_iter().flatten().cloned().collect();
    if let Some(o) = m.get_one::<String>("objective") {
        tc.objective = o.clone();
    }
    tc.fill_gaps = m.get_flag("fill_gaps");
    let out = m.get_one::<PathBuf>("out").expect("required");
    let device = redeem_tracescore::model::device();
    log::info!("device {device:?}, {} runs in the manifests", entries.len());
    redeem_tracescore::train::train(&entries, out, &tc, &device)
}
