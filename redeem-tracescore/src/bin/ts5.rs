//! TraceScore v5 command line: `ts5 pretrain|finetune|predict`.
//!
//!   ts5 pretrain --list TRAIN.txt --out DIR [--steps 30000] [--batch 1024] [--lr 1e-3]
//!   ts5 finetune --list TRAIN.txt --out DIR [--init PRETRAIN_DIR] [--steps 20000] [--batch 192] [--lr 3e-4]
//!   ts5 predict --list EVAL.txt --ckpt DIR --out DIR [--batch 4096]
//!
//! A list holds one dump v3 stem per line (prepared by r5_prep.py).

use anyhow::{bail, Result};
use redeem_tracescore::v5::{data, train};
use std::collections::HashMap;
use std::path::PathBuf;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(cmd) = args.first().cloned() else { bail!("usage: ts5 pretrain|finetune|predict --list FILE ...") };
    let mut kv = HashMap::new();
    let mut i = 1;
    while i < args.len() {
        let Some(k) = args[i].strip_prefix("--") else { bail!("unexpected argument {}", args[i]) };
        let v = args.get(i + 1).cloned().unwrap_or_default();
        kv.insert(k.to_string(), v);
        i += 2;
    }
    let get = |k: &str, d: &str| kv.get(k).cloned().unwrap_or_else(|| d.to_string());
    let num = |k: &str, d: &str| get(k, d).parse::<f64>();
    let list = PathBuf::from(get("list", ""));
    let stems = data::open_list(&list)?;
    let windows: usize = stems.iter().map(|s| s.n).sum();
    eprintln!("{} stems, {windows} windows", stems.len());
    let opts = |steps: &str, batch: &str, lr: &str| -> Result<train::Opts> {
        Ok(train::Opts {
            steps: num("steps", steps)? as usize,
            batch: num("batch", batch)? as usize,
            lr: num("lr", lr)?,
            warmup: num("warmup", "500")? as usize,
            seed: num("seed", "1")? as u64,
            workers: num("workers", "8")? as usize,
            eval_every: num("eval-every", "1000")? as usize,
        })
    };
    let out = PathBuf::from(get("out", "ts5_out"));
    match cmd.as_str() {
        "pretrain" => train::pretrain(&stems, &out, &opts("30000", "1024", "1e-3")?),
        "finetune" => {
            let init = kv.get("init").map(PathBuf::from);
            train::finetune(&stems, init.as_deref(), &out, &opts("20000", "192", "3e-4")?)
        }
        "predict" => train::predict(&stems, &PathBuf::from(get("ckpt", "")), &out, num("batch", "4096")? as usize),
        _ => bail!("unknown command {cmd}"),
    }
}
