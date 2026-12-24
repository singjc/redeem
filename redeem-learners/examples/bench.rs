//! Targets at 1% FDR for one model on one PIN, to compare models quickly:
//!
//! ```text
//! cargo run --release -p redeem-learners --example bench -- <pin> <model> \
//!     [--params '{"trees":30}'] [--iterations 3] [--seeds 42,1,2] [--reset]
//! ```
//!
//! `<model>` is one of `redeem_learners::MODELS`. With several seeds it prints one line per
//! seed and the mean.
use redeem_learners::rescore_with;
use redeem_scoring::{read_pin, MemLimit, RescoreConfig, Sizing};

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let flag = |name: &str| {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
    };
    let [pin, model, ..] = &args[..] else {
        return Err(
            "usage: bench <pin> <model> [--params JSON] [--iterations N] [--seeds A,B] [--reset]"
                .into(),
        );
    };
    let params: serde_json::Value = match flag("--params") {
        Some(p) => serde_json::from_str(p).map_err(|e| e.to_string())?,
        None => serde_json::Value::Null,
    };
    let iterations = flag("--iterations")
        .map_or(Ok(3), |v| v.parse())
        .map_err(|e| format!("{e}"))?;
    let seeds: Vec<u64> = flag("--seeds")
        .map_or("42", String::as_str)
        .split(',')
        .map(|s| s.parse().map_err(|e| format!("{e}")))
        .collect::<Result<_, _>>()?;
    let reset = args.iter().any(|a| a == "--reset");
    let spill = std::env::temp_dir().join("redeem-bench");
    std::fs::create_dir_all(&spill).map_err(|e| e.to_string())?;
    let pin = read_pin(
        std::path::Path::new(pin),
        MemLimit {
            bytes: 4 << 30,
            spill_dir: spill,
            sizing: Sizing::Fixed,
        },
    )?;
    let mut total = 0;
    for &seed in &seeds {
        let cfg = RescoreConfig {
            iterations,
            seed,
            reset,
            ..RescoreConfig::default()
        };
        let start = std::time::Instant::now();
        let scored = rescore_with(&pin, model, &params, &cfg)?;
        let found = pin
            .meta
            .iter()
            .zip(&scored.q)
            .filter(|(m, q)| m.label > 0 && **q <= 0.01)
            .count();
        total += found;
        println!(
            "{model} reset={reset} seed={seed} {:.1}s targets@1%={found}",
            start.elapsed().as_secs_f64()
        );
    }
    if seeds.len() > 1 {
        println!(
            "{model} reset={reset} mean targets@1%={:.0}",
            total as f64 / seeds.len() as f64
        );
    }
    Ok(())
}
