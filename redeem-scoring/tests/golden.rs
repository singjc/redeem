use redeem_scoring::{percolate, run, run_scored, MemLimit, PercolatorConfig, Sizing};
use std::path::PathBuf;

fn data(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data")
        .join(name)
}

#[test]
fn golden_training_cases_match_andes() {
    for (case, pin) in [
        ("svm_train", "svm_ref.pin"),
        ("svm_train_tdc", "svm_ref.pin"),
        ("folds_train", "folds_ref.pin"),
        ("collision_train", "fold_collision.pin"),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("result.target.psms");
        let decoy = dir.path().join("result.decoy.psms");
        let weights = dir.path().join("result.weights");
        let args = vec![
            "--seed".into(),
            "42".into(),
            "--results-psms".into(),
            target.to_string_lossy().into_owned(),
            "--decoy-results-psms".into(),
            decoy.to_string_lossy().into_owned(),
            "--weights".into(),
            weights.to_string_lossy().into_owned(),
            "--only-psms".into(),
            "-Y".into(),
            "--num-threads".into(),
            "2".into(),
            data(pin).to_string_lossy().into_owned(),
        ];
        run(
            &args,
            MemLimit {
                bytes: 1 << 30,
                spill_dir: dir.path().to_path_buf(),
                sizing: Sizing::Fixed,
            },
        )
        .unwrap();
        for file in ["result.target.psms", "result.decoy.psms", "result.weights"] {
            assert_eq!(
                std::fs::read(dir.path().join(file)).unwrap(),
                std::fs::read(data("golden").join(case).join(file)).unwrap(),
                "{case}: {file} differs"
            );
        }
    }
}

#[test]
fn golden_static_cases_match_andes() {
    for (case, tdc) in [("svm_static_mixmax", false), ("svm_static_tdc", true)] {
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("result.target.psms");
        let decoy = dir.path().join("result.decoy.psms");
        let mut args = vec![
            "--seed".into(),
            "42".into(),
            "--results-psms".into(),
            target.to_string_lossy().into_owned(),
            "--decoy-results-psms".into(),
            decoy.to_string_lossy().into_owned(),
            "--only-psms".into(),
            "--static".into(),
            "--override".into(),
            "--init-weights".into(),
            data("svm_ref_perc.weights").to_string_lossy().into_owned(),
        ];
        if tdc {
            args.push("-Y".into());
        }
        args.extend([
            "--num-threads".into(),
            "2".into(),
            data("svm_ref.pin").to_string_lossy().into_owned(),
        ]);
        let limit = MemLimit {
            bytes: 1 << 30,
            spill_dir: dir.path().to_path_buf(),
            sizing: Sizing::Fixed,
        };
        run(&args, limit.clone()).unwrap();
        let expect = |what: &str| {
            for file in ["result.target.psms", "result.decoy.psms"] {
                assert_eq!(
                    std::fs::read(dir.path().join(file)).unwrap(),
                    std::fs::read(data("golden").join(case).join(file)).unwrap(),
                    "{case}, {what}: {file} differs"
                );
            }
        };
        expect("run");
        for file in ["result.target.psms", "result.decoy.psms"] {
            std::fs::remove_file(dir.path().join(file)).unwrap();
        }
        // The same static scores handed in from outside give the same files: without -Y
        // `percolate` returns every row's score in PIN order.
        let all_rows = |pin: &_, cfg: &PercolatorConfig| {
            let cfg = PercolatorConfig {
                tdc: false,
                ..cfg.clone()
            };
            percolate(pin, &cfg).map(|p| p.scores)
        };
        run_scored(&args, limit.clone(), all_rows).unwrap();
        expect("run_scored");
        let nan_first = |pin: &_, cfg: &PercolatorConfig| {
            all_rows(pin, cfg).map(|mut s| {
                s[0] = f64::NAN;
                s
            })
        };
        let err = run_scored(&args, limit, nan_first).unwrap_err();
        assert!(err.contains("not finite"), "{case}: {err}");
    }
}
