//! Point a checkpoint's untrained instrument contexts at their nearest trained parent.
//!
//! usage: foundation_context_fallback CKPT_DIR OUT_DIR
//!
//! A structured-context checkpoint has an embedding row for every context of its fixed
//! vocabulary, but training only reaches the contexts (and component values) its corpus carries.
//! A context whose instrument model was never trained, such as one only held-out datasets use,
//! would embed that model's random initial factor row. Trained contexts are read from the
//! checkpoint itself, per instrument table (non-zero context base rows, see
//! `trained_instrument_contexts`), and `model.peptide.instrument_context.inference_ids` is
//! rewritten so every context a caller names resolves to its nearest ancestor whose components
//! are all trained in every table (see
//! `FoundationInstrumentContextSpec::trained_inference_ids_per_table`). Corpus-driven training and
//! scoring read context ids directly and are unaffected; caller-named contexts
//! (`PredictionInput`) and exported name-indexed tables follow `inference_ids`.
//!
//! OUT_DIR gets the rewritten `metadata.yaml`, `model.safetensors` (hard link, else copy) and
//! `context_fallback.tsv` (one row per context: trained flag per table in name order, old and
//! new inference context).

use anyhow::{Context, Result};
use candle_core::Device;
use redeem_properties::foundation::acquisition_context::FoundationInstrumentContextSpec;
use redeem_properties::foundation::layers::trained_instrument_contexts;
use serde_yaml::Value;
use std::fmt::Write as _;
use std::path::PathBuf;

fn main() -> Result<()> {
    let args: Vec<PathBuf> = std::env::args().skip(1).map(PathBuf::from).collect();
    anyhow::ensure!(
        args.len() == 2,
        "usage: foundation_context_fallback CKPT_DIR OUT_DIR"
    );
    let (input, out) = (&args[0], &args[1]);
    anyhow::ensure!(
        !out.join("model.safetensors").exists(),
        "{} already holds a model.safetensors",
        out.display()
    );
    let metadata_path = input.join("metadata.yaml");
    let mut metadata: Value = serde_yaml::from_str(
        &std::fs::read_to_string(&metadata_path)
            .with_context(|| format!("read {}", metadata_path.display()))?,
    )?;
    let names: Vec<String> = metadata
        .get("instrument_names")
        .cloned()
        .map(serde_yaml::from_value)
        .transpose()?
        .unwrap_or_default();
    let context = metadata
        .get_mut("model")
        .and_then(|m| m.get_mut("peptide"))
        .and_then(|p| p.get_mut("instrument_context"))
        .filter(|c| !c.is_null())
        .context("metadata has no model.peptide.instrument_context (free-text checkpoint)")?;
    let mut spec: FoundationInstrumentContextSpec = serde_yaml::from_value(context.clone())?;
    spec.validate(spec.len()).map_err(anyhow::Error::msg)?;

    let weights = input.join("model.safetensors");
    let tensors = candle_core::safetensors::load(&weights, &Device::Cpu)
        .with_context(|| format!("load {}", weights.display()))?;
    let tables = trained_instrument_contexts(&tensors, spec.len())?
        .context("checkpoint has no factorized instrument-context table")?;
    drop(tensors);
    anyhow::ensure!(
        !tables.is_empty(),
        "no instrument-context table was trained"
    );
    let flags: Vec<Vec<bool>> = tables.iter().map(|(_, t)| t.clone()).collect();
    let fallback = spec
        .trained_inference_ids_per_table(&flags)
        .map_err(anyhow::Error::msg)?;

    let name = |id: u32| {
        names
            .get(id as usize)
            .cloned()
            .unwrap_or_else(|| id.to_string())
    };
    let mut report = String::from(
        "id\tkey\ttrained_per_table\tinference_id\tinference_key\tfallback_id\tfallback_key\n",
    );
    let mut changed = 0usize;
    for (i, &new) in fallback.iter().enumerate() {
        let old = spec.inference_id(i as u32);
        changed += usize::from(old != new);
        let per_table: String = flags.iter().map(|t| if t[i] { '1' } else { '0' }).collect();
        writeln!(
            report,
            "{i}\t{}\t{per_table}\t{old}\t{}\t{new}\t{}",
            name(i as u32),
            name(old),
            name(new)
        )?;
    }
    spec.inference_ids = fallback;
    spec.validate(spec.len()).map_err(anyhow::Error::msg)?;
    *context = serde_yaml::to_value(&spec)?;

    std::fs::create_dir_all(out)?;
    std::fs::write(out.join("context_fallback.tsv"), report)?;
    std::fs::write(out.join("metadata.yaml"), serde_yaml::to_string(&metadata)?)?;
    let target = out.join("model.safetensors");
    if std::fs::hard_link(&weights, &target).is_err() {
        std::fs::copy(&weights, &target)
            .with_context(|| format!("copy {} to {}", weights.display(), target.display()))?;
    }
    for (table, trained) in &tables {
        println!(
            "table={table} trained_contexts={}",
            trained.iter().filter(|&&t| t).count()
        );
    }
    println!(
        "contexts={} tables={} remapped={changed} out={}",
        spec.len(),
        tables.len(),
        out.display()
    );
    Ok(())
}
