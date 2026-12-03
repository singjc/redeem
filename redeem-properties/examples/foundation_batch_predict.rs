//! YAML subprocess bridge. See foundation_batch_predict.md for the contract.
use anyhow::{bail, ensure, Context, Result};
use candle_core::Device;
use redeem_properties::foundation::{
    batch_prediction::BatchPredictionRequest, FoundationModel, ResearchV0520Mobility,
};
use redeem_properties::models::model_interface::PredictionModel;
use std::{
    collections::HashMap,
    io::{Read, Write},
    path::PathBuf,
};

fn main() {
    if let Err(error) = run() {
        eprintln!("{error:#}");
        std::process::exit(1);
    }
}

fn run() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let mut options = HashMap::new();
    while let Some(key) = args.next() {
        if key == "--help" {
            eprintln!("foundation_batch_predict [--rt-ms2-checkpoint DIR --ccs-checkpoint DIR] [--inverse-checkpoint DIR] [--request PATH|-] [--response PATH|-] [--batch-size 32] [--fast-math]\nSupply the property checkpoint pair, inverse checkpoint, or both.\n--fast-math: fused LayerNorm kernel, faster but float-reordered (~1e-6 relative) vs default.");
            return Ok(());
        }
        if key == "--fast-math" {
            redeem_properties::foundation::layers::set_fused_layer_norm(true);
            continue;
        }
        ensure!(
            [
                "--request",
                "--response",
                "--rt-ms2-checkpoint",
                "--ccs-checkpoint",
                "--inverse-checkpoint",
                "--batch-size"
            ]
            .contains(&key.as_str()),
            "unknown option {key}"
        );
        let value = args.next().context("option requires a value")?;
        ensure!(options.insert(key, value).is_none(), "duplicate option");
    }
    let request_path = options.get("--request").map_or("-", String::as_str);
    let response_path = options.get("--response").map_or("-", String::as_str);
    if request_path != "-" && response_path != "-" {
        let request = std::fs::canonicalize(request_path)?;
        let response = PathBuf::from(response_path);
        let resolved = if response.exists() {
            std::fs::canonicalize(&response)?
        } else {
            std::fs::canonicalize(
                response
                    .parent()
                    .filter(|p| !p.as_os_str().is_empty())
                    .unwrap_or(std::path::Path::new(".")),
            )?
            .join(
                response
                    .file_name()
                    .context("response requires a filename")?,
            )
        };
        ensure!(request != resolved, "request and response must differ");
    }
    let mut text = String::new();
    if request_path == "-" {
        std::io::stdin().read_to_string(&mut text)?;
    } else {
        text = std::fs::read_to_string(request_path)?;
    }
    let request: BatchPredictionRequest =
        serde_yaml::from_str(&text).context("parse request YAML")?;
    request.validate()?;
    let batch_size: usize = options.get("--batch-size").map_or(Ok(32), |v| v.parse())?;
    ensure!(batch_size > 0, "batch-size must be positive");
    let predictor = match (
        options.get("--rt-ms2-checkpoint"),
        options.get("--ccs-checkpoint"),
    ) {
        // A checkpoint pair is the original v0.52 student + v0.35 teacher.
        (Some(rt), Some(ccs)) => Some(Box::new(
            ResearchV0520Mobility::load(rt.as_ref(), ccs.as_ref(), Device::Cpu)
                .context("load v0.52 RT/MS2 + v0.35 CCS research checkpoint pair")?,
        ) as Box<dyn PredictionModel + Sync>),
        // A single FoundationModel checkpoint (e.g. a distilled student) predicts RT/CCS/MS2.
        (Some(rt), None) => Some(Box::new(FoundationModel::load(rt, Device::Cpu).context(
            "--rt-ms2-checkpoint without --ccs-checkpoint must be a FoundationModel checkpoint",
        )?) as Box<dyn PredictionModel + Sync>),
        (None, None) => None,
        _ => bail!("--ccs-checkpoint requires --rt-ms2-checkpoint"),
    };
    let inverse = options
        .get("--inverse-checkpoint")
        .map(|p| FoundationModel::load(p, Device::Cpu))
        .transpose()?;
    let response = serde_yaml::to_string(&request.predict(
        predictor.as_deref(),
        inverse.as_ref(),
        batch_size,
    )?)?;
    if response_path == "-" {
        std::io::stdout().lock().write_all(response.as_bytes())?;
    } else {
        // Write a complete temp file next to the destination, then publish it with
        // hard_link, which never replaces an existing response. An interrupted run
        // leaves at most a stray temp file, never a partial `response_path`.
        let final_path = std::path::Path::new(response_path);
        if final_path.exists() {
            bail!("create response {response_path}: file already exists");
        }
        let dir = match final_path.parent() {
            Some(dir) if !dir.as_os_str().is_empty() => dir,
            _ => std::path::Path::new("."),
        };
        let name = final_path
            .file_name()
            .with_context(|| format!("response path {response_path} has no file name"))?;
        let mut temp_name = std::ffi::OsString::from(".");
        temp_name.push(name);
        temp_name.push(format!(".{}.tmp", std::process::id()));
        let temp_path = dir.join(temp_name);
        let written = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temp_path)
            .and_then(|mut file| {
                file.write_all(response.as_bytes())?;
                file.sync_all()
            })
            .and_then(|_| std::fs::hard_link(&temp_path, final_path));
        let _ = std::fs::remove_file(&temp_path);
        if let Err(error) = written {
            bail!("publish response {response_path}: {error}");
        }
    }
    Ok(())
}
