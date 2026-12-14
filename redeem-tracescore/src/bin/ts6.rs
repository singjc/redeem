//! TraceScore v6 command line (round 6).
//!
//!   ts6 ssl     --list TRAIN.txt --out DIR [--steps 20000] [--batch 512]
//!   ts6 tower   --list TRAIN.txt --init SSL_DIR --out DIR [--aux AUX_DIR] [--holdout K/F]
//!   ts6 head    --list TRAIN.txt --init TOWER_DIR --out DIR [--aux AUX_DIR]
//!   ts6 predict --list LIST.txt --ckpt DIR --out DIR [--holdout K/F] [--lib-noise SD]   (holdout: only stems of fold K;
//!               lib-noise: gate X log-normal library intensity noise)
//!
//! A list holds one prepared dump v3 stem per line. AUX_DIR holds optional `<stem name>.label.i8` (labels) and
//! `<stem name>.hard.f32` (hard-pool score) files.

use anyhow::{bail, Context, Result};
use redeem_tracescore::v6::{data, train};
use std::collections::HashMap;
use std::path::PathBuf;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(cmd) = args.first().cloned() else { bail!("usage: ts6 ssl|tower|head|predict --list FILE ...") };
    let mut kv = HashMap::new();
    let mut i = 1;
    while i < args.len() {
        let Some(k) = args[i].strip_prefix("--") else { bail!("unexpected argument {}", args[i]) };
        kv.insert(k.to_string(), args.get(i + 1).cloned().unwrap_or_default());
        i += 2;
    }
    let get = |k: &str, d: &str| kv.get(k).cloned().unwrap_or_else(|| d.to_string());
    let num = |k: &str, d: &str| get(k, d).parse::<f64>().with_context(|| format!("--{k}"));
    let holdout = match kv.get("holdout") {
        Some(v) => {
            let (k, f) = v.split_once('/').context("--holdout K/F")?;
            Some((k.parse::<u64>()?, f.parse::<u64>()?))
        }
        None => None,
    };
    let runs = data::open_list(&PathBuf::from(get("list", "")), kv.get("aux").map(PathBuf::from).as_deref())?;
    eprintln!("{} stems, {} windows", runs.len(), runs.iter().map(|r| r.s.n).sum::<usize>());
    let opts = |steps: &str, batch: &str, lr: &str| -> Result<train::Opts> {
        Ok(train::Opts {
            steps: num("steps", steps)? as usize,
            batch: num("batch", batch)? as usize,
            lr: num("lr", lr)?,
            warmup: num("warmup", "500")? as usize,
            seed: num("seed", "1")? as u64,
            workers: num("workers", "14")? as usize,
            eval_every: num("eval-every", "1000")? as usize,
        })
    };
    let out = PathBuf::from(get("out", "ts6_out"));
    let init = PathBuf::from(get("init", ""));
    match cmd.as_str() {
        "ssl" => train::ssl(&runs, &out, &opts("20000", "512", "1e-3")?),
        "tower" => train::supervised(&runs, &init, &out, &opts("15000", "480", "3e-4")?, "tower", holdout),
        "head" => train::supervised(&runs, &init, &out, &opts("6000", "480", "1e-3")?, "head", holdout),
        "predict" => train::predict(
            &runs,
            &PathBuf::from(get("ckpt", "")),
            &out,
            num("batch", "1024")? as usize,
            holdout,
            num("lib-noise", "0")? as f32,
        ),
        _ => bail!("unknown command {cmd}"),
    }
}
