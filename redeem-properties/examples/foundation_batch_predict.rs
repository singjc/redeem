//! YAML subprocess bridge. See foundation_batch_predict.md for the contract.
use anyhow::{bail, ensure, Context, Result};
use candle_core::Device;
use redeem_properties::foundation::{
    batch_prediction::BatchPredictionRequest, FoundationModel, FoundationPredictor,
    FoundationPredictorConfig, ResearchV0520Mobility,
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
        // Production checkpoints first; else the original v0.52 student + v0.35 teacher.
        (Some(rt), Some(ccs)) => Some(
            match FoundationPredictor::load(FoundationPredictorConfig::new(rt, ccs), Device::Cpu) {
                Ok(p) => Box::new(p) as Box<dyn PredictionModel + Sync>,
                Err(production) => Box::new(
                    ResearchV0520Mobility::load(rt.as_ref(), ccs.as_ref(), Device::Cpu)
                        .with_context(|| {
                            format!("not a production checkpoint pair either: {production:#}")
                        })?,
                ),
            },
        ),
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
        // Do not truncate an existing response or leave a stale partial success.
        let mut file = match std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(response_path)
        {
            Ok(file) => file,
            Err(error) => bail!("create response {response_path}: {error}"),
        };
        if let Err(error) = file
            .write_all(response.as_bytes())
            .and_then(|_| file.sync_all())
        {
            drop(file);
            let _ = std::fs::remove_file(response_path);
            return Err(error.into());
        }
    }
    Ok(())
}
