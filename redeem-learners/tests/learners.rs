//! Every registered model through `rescore_with` on the redeem-scoring fixture PIN, with
//! plain target-decoy competition and with RESET.
use redeem_learners::{rescore_with, MODELS};
use redeem_scoring::{read_pin, MemLimit, RescoreConfig, Sizing};
use std::path::PathBuf;

fn pin() -> redeem_scoring::Pin {
    let path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../redeem-scoring/tests/data/svm_ref.pin");
    read_pin(
        &path,
        MemLimit {
            bytes: 1 << 30,
            spill_dir: std::env::temp_dir(),
            sizing: Sizing::Fixed,
        },
    )
    .unwrap()
}

#[test]
fn every_model_is_bounded_deterministic_and_finds_targets() {
    let p = pin();
    for reset in [false, true] {
        let cfg = RescoreConfig {
            iterations: 2,
            reset,
            ..RescoreConfig::default()
        };
        for &model in MODELS {
            let a = rescore_with(&p, model, &serde_json::Value::Null, &cfg).unwrap();
            let b = rescore_with(&p, model, &serde_json::Value::Null, &cfg).unwrap();
            assert_eq!(a.q, b.q, "{model} reset={reset} is not deterministic");
            assert_eq!(a.score.len(), p.rows.len());
            assert!(a.q.iter().chain(&a.pep).all(|x| (0.0..=1.0).contains(x)));
            // The fixture has ~100 targets. RESET counts each estimating decoy, and its +1,
            // twice, so the smallest q it can reach is ~2%.
            let fdr = if reset { 0.05 } else { 0.01 };
            let found =
                a.q.iter()
                    .zip(&p.meta)
                    .filter(|(q, m)| **q <= fdr && m.label > 0)
                    .count();
            assert!(
                found > 0,
                "{model} reset={reset} finds no target at q <= {fdr}"
            );
        }
    }
}

#[test]
fn unknown_models_and_parameters_are_errors() {
    let p = pin();
    let cfg = RescoreConfig::default();
    assert!(rescore_with(&p, "forest", &serde_json::Value::Null, &cfg).is_err());
    let typo = serde_json::json!({ "treez": 5 });
    assert!(rescore_with(&p, "gbdt", &typo, &cfg)
        .unwrap_err()
        .contains("treez"));
    for (model, params) in [
        ("gbdt", serde_json::json!({ "init": "foo" })),
        ("gbdt", serde_json::json!({ "subsample": 0.0 })),
        ("gbdt", serde_json::json!({ "subsample": 1.5 })),
        ("mlp", serde_json::json!({ "base": "x" })),
    ] {
        assert!(
            rescore_with(&p, model, &params, &cfg).is_err(),
            "{model} {params}"
        );
    }
}
