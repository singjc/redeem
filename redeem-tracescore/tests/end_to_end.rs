//! End-to-end check on a synthetic dump: train a few steps, reload, predict, export ONNX.
//!
//! Positives carry a coelution pattern on the library-weighted fragments, negatives are noise, so
//! the model must reach a high validation AUC. With `TRACESCORE_PARITY_DIR` set, the test also
//! writes the exported model, a batch of inputs and the candle outputs for the ORT parity script.

use half::f16;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use redeem_tracescore::config::TrainConfig;
use redeem_tracescore::data::{HostBatch, ManifestEntry, RunDump};
use redeem_tracescore::{checkpoint, train, FMETA_SIZE, FRAG_SIZE, MS1_SIZE};
use std::io::Write;
use std::path::Path;

const K: usize = 6;
const N: usize = 3000;

fn write_dump(dir: &Path, name: &str, seed: u64) -> ManifestEntry {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let stem = dir.join(name);
    let s = stem.to_string_lossy().into_owned();
    let mut frag = Vec::with_capacity(N * FRAG_SIZE * 2);
    let mut ms1 = Vec::with_capacity(N * MS1_SIZE * 2);
    let mut fmeta = Vec::with_capacity(N * FMETA_SIZE * 4);
    let mut scalars = Vec::with_capacity(N * K * 4);
    let mut labels = String::from("row\tlabel\tgroup\tdecoy\tprecursor_id\tnetwork_score\n");
    for row in 0..N {
        let group = row / 3;
        let label: i8 = match row % 3 {
            0 => 1,
            1 => 0,
            _ => {
                if rng.gen_bool(0.2) {
                    -1
                } else {
                    0
                }
            }
        };
        let lib: Vec<f32> = (0..12)
            .map(|i| if i < 10 { rng.gen_range(0.1..1.0) } else { 0.0 })
            .collect();
        for (f, &l) in lib.iter().enumerate() {
            for t in 0..32 {
                for _ in 0..8 {
                    let peak = if label == 1 && f < 10 {
                        50.0 * l * (-((t as f32 - 16.0).powi(2)) / 18.0).exp()
                    } else {
                        0.0
                    };
                    let v = peak + rng.gen_range(0.0..8.0f32);
                    frag.extend_from_slice(&f16::from_f32(v).to_le_bytes());
                }
            }
        }
        for _ in 0..MS1_SIZE {
            ms1.extend_from_slice(&f16::from_f32(rng.gen_range(0.0..5.0)).to_le_bytes());
        }
        for &l in &lib {
            for (j, v) in [
                l,
                2.0,
                1.0,
                rng.gen_range(0.2..1.5),
                if label == 1 {
                    1.0
                } else {
                    rng.gen_range(-15.0..15.0)
                },
            ]
            .iter()
            .enumerate()
            {
                let v = if j == 4 && rng.gen_bool(0.05) {
                    f32::NAN
                } else {
                    *v
                };
                fmeta.extend_from_slice(&v.to_le_bytes());
            }
        }
        for j in 0..K {
            let v = if j == 0 && label == 1 {
                rng.gen_range(0.5..1.0f32)
            } else {
                rng.gen_range(0.0..1.0)
            };
            scalars.extend_from_slice(&(v * 100.0).to_le_bytes());
        }
        // Row 3g is the target's coeluting peak, 3g+2 another target peak, 3g+1 the decoy.
        let decoy = row % 3 == 1;
        let network = if label == 1 { 1.0 } else { -1.0 } + rng.gen_range(-1.5..1.5f32);
        labels.push_str(&format!(
            "{row}\t{label}\t{group}\t{}\t{}\t{network}\n",
            u8::from(decoy),
            2 * group + usize::from(decoy)
        ));
    }
    std::fs::write(format!("{s}.frag.f16"), frag).unwrap();
    std::fs::write(format!("{s}.ms1.f16"), ms1).unwrap();
    std::fs::write(format!("{s}.fmeta.f32"), fmeta).unwrap();
    std::fs::write(format!("{s}.scalars.f32"), scalars).unwrap();
    let names: Vec<String> = (0..K).map(|j| format!("s{j}")).collect();
    let meta = serde_json::json!({
        "layout": "compact", "n": N, "scalars": names,
        "run": {"names": ["cycle_time", "gradient", "im"], "values": [seed as f32, 600.0, 0.0]},
    });
    std::fs::write(format!("{s}.v2.json"), meta.to_string()).unwrap();
    let lp = dir.join(format!("{name}.tlabels.tsv"));
    std::fs::write(&lp, labels).unwrap();
    ManifestEntry {
        dataset: "synthetic".into(),
        stem: s,
        labels: Some(lp),
    }
}

#[test]
fn bag_objective_with_network_score() {
    let dir = std::env::temp_dir().join(format!("tracescore-bag-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let entries = vec![
        write_dump(&dir, "runA.cross_run", 3),
        write_dump(&dir, "runB.cross_run", 4),
    ];
    let tc = TrainConfig {
        epochs: 3,
        batch: 256,
        warmup_steps: 5,
        validation_share: 0.1,
        patience: 3,
        objective: "bag".into(),
        extra_scalars: vec!["network_score".into()],
        fill_gaps: true,
        ..Default::default()
    };
    let device = candle_core::Device::Cpu;
    let out = dir.join("model");
    train::train(&entries, &out, &tc, &device).unwrap();
    let log = std::fs::read_to_string(out.join("train_log.tsv")).unwrap();
    // Synthetic data is too small for many targets at 1 % TDC: check that decoys mostly lose.
    let decoy_win = log
        .lines()
        .skip(1)
        .map(|l| {
            let c: Vec<&str> = l.split('\t').collect();
            c[10].parse::<usize>().unwrap();
            c[9].parse::<f64>().unwrap()
        })
        .fold(1.0, f64::min);
    assert!(decoy_win < 0.3, "decoys win {decoy_win}\n{log}");
    let (model, _) = checkpoint::load(&out.join("best"), &device).unwrap();
    assert!(model.cfg.fill_gaps);
    assert_eq!(model.cfg.scalar_names.last().unwrap(), "network_score");
    train::eval::predict(&model, &entries, &dir.join("pred"), 512, &device).unwrap();
    let bytes = std::fs::metadata(dir.join("pred/runA.cross_run.pred.f32")).unwrap().len() as usize;
    assert_eq!(bytes, N * (1 + model.cfg.embedding) * 4);
}

#[test]
fn train_predict_export() {
    let dir = std::env::var("TRACESCORE_PARITY_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|_| {
            std::env::temp_dir().join(format!("tracescore-test-{}", std::process::id()))
        });
    std::fs::create_dir_all(&dir).unwrap();
    let entries = vec![
        write_dump(&dir, "runA.cross_run", 1),
        write_dump(&dir, "runB.cross_run", 2),
    ];
    let tc = TrainConfig {
        epochs: 3,
        batch: 256,
        warmup_steps: 5,
        validation_share: 0.1,
        patience: 3,
        ..Default::default()
    };
    let device = candle_core::Device::Cpu;
    let out = dir.join("model");
    train::train(&entries, &out, &tc, &device).unwrap();
    let log = std::fs::read_to_string(out.join("train_log.tsv")).unwrap();
    let best = log
        .lines()
        .skip(1)
        .map(|l| l.split('\t').nth(5).unwrap().parse::<f64>().unwrap())
        .fold(0.0, f64::max);
    assert!(best > 0.9, "validation AUC {best}\n{log}");
    let t: serde_json::Value = serde_json::from_slice(
        &std::fs::read(out.join("telemetry/epoch_000.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(t["schema"], "redeem.tracescore.telemetry/v1");
    let g = &t["groups"][0]["windows"];
    assert!(g.as_array().unwrap().iter().any(|w| w["decoy"] == true));
    assert_eq!(g[0]["frag"].as_array().unwrap().len(), 12);
    assert!(out.join("steps.tsv").exists());

    let (model, _) = checkpoint::load(&out.join("best"), &device).unwrap();
    let dump = RunDump::open(&entries[0].stem).unwrap();
    let rows: Vec<(u32, u32)> = (0..64).map(|r| (0, r)).collect();
    let batch = HostBatch::gather(std::slice::from_ref(&dump), &rows);
    let (logit, emb) = train::eval::score(&model, &batch, &device).unwrap();
    assert_eq!(logit.len(), 64);
    assert!(logit.iter().chain(emb.iter()).all(|v| v.is_finite()));

    #[cfg(feature = "onnx-export")]
    {
        let onnx = dir.join("tracescore.onnx");
        redeem_tracescore::export::export(&out.join("best"), &onnx).unwrap();
        assert!(onnx.exists());
        let raw = |v: &[f32], name: &str| {
            let mut f = std::fs::File::create(dir.join(name)).unwrap();
            for x in v {
                f.write_all(&x.to_le_bytes()).unwrap();
            }
        };
        raw(&batch.frag, "in.frag.f32");
        raw(&batch.ms1, "in.ms1.f32");
        raw(&batch.fmeta, "in.fmeta.f32");
        raw(&batch.scalars, "in.scalars.f32");
        raw(&batch.run, "in.run.f32");
        raw(&logit, "out.logit.f32");
        raw(&emb, "out.embedding.f32");
    }
}
