//! Average foundation checkpoints (uniform weight averaging of the last epochs).
//!
//! usage: foundation_average OUT_DIR CKPT_DIR CKPT_DIR...
//!
//! Every CKPT_DIR holds `model.safetensors` and `metadata.yaml` (an `epoch_NNN` directory of a
//! training run). All checkpoints must have the same tensor names, shapes and dtypes, so they
//! must come from one run (or one architecture and config). Floating-point tensors are averaged
//! in f32 and stored in their original dtype; other tensors are copied from the last checkpoint.
//! OUT_DIR gets the averaged `model.safetensors`, the last checkpoint's `metadata.yaml` (same
//! config and target normalization, so it loads like any checkpoint) and `averaged_from.txt`.

use anyhow::{Context, Result};
use candle_core::{DType, Device, Tensor};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

fn load(dir: &Path) -> Result<HashMap<String, Tensor>> {
    let path = dir.join("model.safetensors");
    candle_core::safetensors::load(&path, &Device::Cpu)
        .with_context(|| format!("load {}", path.display()))
}

fn is_float(dtype: DType) -> bool {
    matches!(dtype, DType::F16 | DType::BF16 | DType::F32 | DType::F64)
}

fn main() -> Result<()> {
    let args: Vec<PathBuf> = std::env::args().skip(1).map(PathBuf::from).collect();
    anyhow::ensure!(
        args.len() >= 3,
        "usage: foundation_average OUT_DIR CKPT_DIR CKPT_DIR..."
    );
    let (out, inputs) = (&args[0], &args[1..]);
    anyhow::ensure!(
        !out.join("model.safetensors").exists(),
        "{} already holds a model.safetensors",
        out.display()
    );

    let first = load(&inputs[0])?;
    let mut sums: HashMap<String, Tensor> = HashMap::new();
    for (name, tensor) in &first {
        if is_float(tensor.dtype()) {
            sums.insert(name.clone(), tensor.to_dtype(DType::F32)?);
        }
    }
    let mut last = first;
    for dir in &inputs[1..] {
        let current = load(dir)?;
        anyhow::ensure!(
            current.len() == last.len(),
            "{}: {} tensors, expected {}",
            dir.display(),
            current.len(),
            last.len()
        );
        for (name, tensor) in &current {
            let reference = last
                .get(name)
                .with_context(|| format!("{}: unexpected tensor {name}", dir.display()))?;
            anyhow::ensure!(
                tensor.dims() == reference.dims() && tensor.dtype() == reference.dtype(),
                "{}: tensor {name} is {:?} {:?}, expected {:?} {:?}",
                dir.display(),
                tensor.dims(),
                tensor.dtype(),
                reference.dims(),
                reference.dtype()
            );
            if let Some(sum) = sums.get_mut(name) {
                *sum = (&*sum + tensor.to_dtype(DType::F32)?)?;
            }
        }
        last = current;
    }

    let n = inputs.len() as f64;
    let mut averaged: HashMap<String, Tensor> = HashMap::with_capacity(last.len());
    for (name, tensor) in last {
        let value = match sums.remove(&name) {
            Some(sum) => (sum / n)?.to_dtype(tensor.dtype())?,
            None => tensor,
        };
        averaged.insert(name, value);
    }

    std::fs::create_dir_all(out)?;
    // Stage all three files, then publish: a failure leaves no partial checkpoint behind, so the
    // same command can be retried.
    let files = ["model.safetensors", "metadata.yaml", "averaged_from.txt"];
    let staged = |name: &str| out.join(format!(".{name}.partial"));
    let newest = inputs.last().expect("at least two inputs");
    let listing: Vec<String> = inputs.iter().map(|p| p.display().to_string()).collect();
    let stage = || -> Result<()> {
        candle_core::safetensors::save(&averaged, staged(files[0]))?;
        std::fs::copy(newest.join("metadata.yaml"), staged(files[1]))
            .with_context(|| format!("copy {}/metadata.yaml", newest.display()))?;
        std::fs::write(
            staged(files[2]),
            format!(
                "uniform average of {} checkpoints; metadata.yaml from the last\n{}\n",
                inputs.len(),
                listing.join("\n")
            ),
        )?;
        // The model last, so a directory with model.safetensors is always complete.
        for name in files.iter().rev() {
            std::fs::rename(staged(name), out.join(name))?;
        }
        Ok(())
    };
    if let Err(error) = stage() {
        for name in files {
            let _ = std::fs::remove_file(staged(name));
        }
        return Err(error);
    }
    println!(
        "averaged {} checkpoints ({} tensors) into {}",
        inputs.len(),
        averaged.len(),
        out.display()
    );
    Ok(())
}
