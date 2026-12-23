use assert_cmd::Command;
use std::collections::HashMap;
use std::fs;
use tempfile::tempdir;

fn data_path(name: &str) -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../redeem-scoring/tests/data")
        .join(name)
}

fn read_psm_scores(path: &std::path::Path) -> HashMap<String, (f64, f64)> {
    let text = fs::read_to_string(path).unwrap();
    let mut rows = HashMap::new();
    for line in text.lines().skip(1) {
        let cells: Vec<_> = line.split('\t').collect();
        if cells.len() >= 3 {
            rows.insert(
                cells[0].to_string(),
                (cells[1].parse().unwrap(), cells[2].parse().unwrap()),
            );
        }
    }
    rows
}

#[test]
fn score_svm_matches_golden_and_report_is_written() {
    let dir = tempdir().unwrap();
    let cfg = dir.path().join("score.json");
    let out = dir.path().join("score.tsv");
    fs::write(&cfg, r#"{"seed":42,"train_fdr":0.01}"#).unwrap();
    let pin = data_path("svm_ref.pin");
    Command::cargo_bin("redeem")
        .unwrap()
        .args(["classifiers", "score"])
        .arg(&pin)
        .arg(&cfg)
        .args(["-o"])
        .arg(&out)
        .assert()
        .success();

    let pin_rows = fs::read_to_string(&pin).unwrap().lines().count() - 1;
    let output = fs::read_to_string(&out).unwrap();
    let mut lines = output.lines();
    let header = lines.next().unwrap();
    assert!(header.ends_with("d_score\tspectrum_q\tpep"));
    assert_eq!(lines.count(), pin_rows);

    let golden = read_psm_scores(&data_path("golden/svm_train_tdc/result.target.psms"));
    let mut expected = golden
        .iter()
        .filter(|(_, (_, q))| *q <= 0.01)
        .map(|(id, _)| id.clone())
        .collect::<Vec<_>>();
    expected.sort();
    let mut observed = Vec::new();
    for line in output.lines().skip(1) {
        let cells: Vec<_> = line.split('\t').collect();
        if cells.len() >= 14 && !cells[12].is_empty() && cells[12].parse::<f64>().unwrap() <= 0.01 {
            observed.push(cells[0].to_string());
            let golden_score = golden.get(cells[0]).unwrap().0;
            let score: f64 = cells[11].parse().unwrap();
            assert!((score - golden_score).abs() <= 1e-6 * golden_score.abs().max(1.0));
        }
    }
    observed.sort();
    assert_eq!(observed, expected);

    let report = std::path::Path::new("redeem_score_svm.html");
    assert!(report.exists());
    let _ = fs::remove_file(report);
}

#[test]
fn score_lda_writes_valid_output() {
    let dir = tempdir().unwrap();
    let cfg = dir.path().join("score.json");
    let out = dir.path().join("score.tsv");
    fs::write(&cfg, r#"{"seed":42,"model_type":"lda","max_iterations":1}"#).unwrap();
    Command::cargo_bin("redeem")
        .unwrap()
        .args(["classifiers", "score"])
        .arg(data_path("svm_ref.pin"))
        .arg(&cfg)
        .args(["-o"])
        .arg(&out)
        .arg("--no-report")
        .assert()
        .success();
    let text = fs::read_to_string(out).unwrap();
    assert!(
        text.lines()
            .next()
            .unwrap()
            .ends_with("d_score\tspectrum_q\tpep")
    );
}
