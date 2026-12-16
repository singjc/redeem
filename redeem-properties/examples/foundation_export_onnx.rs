//! Export a Foundation checkpoint as one ONNX graph that returns RT, CCS and MS2 together.
//!
//! Usage: foundation_export_onnx <checkpoint_dir> <out_dir>
//!
//! Writes `<out_dir>/model.onnx` (embedded weights), `<out_dir>/manifest.json`
//! (input/output contract plus the RT/CCS de-normalization constants) and
//! `<out_dir>/instrument_contexts.tsv` (`instrument_ids` value for each acquisition-context key;
//! id 0 is `unknown`, pass it with `instrument_present = 0`). Untrained contexts are already
//! aliased to their trained parent inside the graph when the checkpoint carries a fallback table.
use anyhow::{bail, Context, Result};
use candle_core::Device;
use redeem_properties::foundation::FoundationModel;
use std::{fs, path::PathBuf, time::Instant};

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [checkpoint, out] = args.as_slice() else {
        bail!("usage: foundation_export_onnx <checkpoint_dir> <out_dir>")
    };
    let out = PathBuf::from(out);
    fs::create_dir_all(&out)?;

    let started = Instant::now();
    let model = FoundationModel::load(checkpoint, Device::Cpu)
        .with_context(|| format!("load Foundation checkpoint {checkpoint}"))?;
    let manifest = model.export_manifest()?;
    model
        .save_forward_onnx_from_weights(out.join("model.onnx"))
        .map_err(|error| anyhow::anyhow!("export ONNX: {error}"))?;
    fs::write(
        out.join("manifest.json"),
        serde_json::to_string_pretty(&manifest)?,
    )?;
    let mut contexts = String::from("instrument_id\tkey\n");
    for (id, key) in model.instrument_names().iter().enumerate() {
        contexts.push_str(&format!("{id}\t{key}\n"));
    }
    fs::write(out.join("instrument_contexts.tsv"), contexts)?;
    let bytes = fs::metadata(out.join("model.onnx"))?.len();
    println!(
        "exported {} ({:.1} MB) in {:.1}s",
        out.join("model.onnx").display(),
        bytes as f64 / 1e6,
        started.elapsed().as_secs_f64()
    );
    Ok(())
}
