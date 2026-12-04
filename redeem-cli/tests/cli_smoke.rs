//! CLI binary smoke tests using assert_cmd.
//!
//! These tests exercise the compiled `redeem` binary to verify that
//! argument parsing, help text, and error handling work end-to-end.

use assert_cmd::Command;
use predicates::prelude::*;

fn cmd() -> Command {
    Command::cargo_bin("redeem").unwrap()
}

// ---------------------------------------------------------------------------
// Top-level
// ---------------------------------------------------------------------------

#[test]
fn no_args_shows_help() {
    cmd()
        .assert()
        .failure()
        .stderr(predicate::str::contains("Usage"));
}

#[test]
fn help_flag() {
    cmd()
        .arg("--help")
        .assert()
        .success()
        .stdout(predicate::str::contains("properties"))
        .stdout(predicate::str::contains("classifiers"));
}

#[test]
fn version_flag() {
    cmd()
        .arg("--version")
        .assert()
        .success()
        .stdout(predicate::str::contains("redeem"));
}

// ---------------------------------------------------------------------------
// Properties subcommand
// ---------------------------------------------------------------------------

#[test]
fn properties_no_subcommand_errors() {
    // The CLI hits unreachable!() when no subcommand is given to `properties`
    cmd().arg("properties").assert().failure();
}

#[test]
fn properties_train_no_config_prints_template() {
    cmd()
        .args(["properties", "train"])
        .assert()
        .success()
        .stdout(predicate::str::contains("\"train_data\""))
        .stdout(predicate::str::contains("\"model_arch\""))
        .stderr(predicate::str::contains("No config file provided"));
}

#[test]
fn properties_train_nonexistent_config_errors() {
    cmd()
        .args(["properties", "train", "/nonexistent/config.json"])
        .assert()
        .failure();
}

#[test]
fn properties_train_malformed_foundation_config_fails_before_training() {
    // End to end through the real `redeem` clap parser: a malformed explicit
    // foundation block must abort instead of silently training with defaults.
    let dir = tempfile::tempdir().unwrap();
    let config = dir.path().join("train.json");
    let output = dir.path().join("foundation_model");
    std::fs::write(
        &config,
        r#"{
          "model_arch": "foundation",
          "train_data": "/nonexistent/prepared_run.yaml",
          "foundation": {"batch_size": "eight"}
        }"#,
    )
    .unwrap();
    cmd()
        .args(["properties", "train"])
        .arg(&config)
        .arg("--output_file")
        .arg(&output)
        .assert()
        .failure()
        .stderr(predicate::str::contains(
            "Invalid 'foundation' training config",
        ))
        .stderr(
            predicate::str::contains("batch_size").or(predicate::str::contains("invalid type")),
        );
    assert!(!output.exists(), "no training output may be created");
}

#[test]
fn properties_inference_no_config_prints_template() {
    cmd()
        .args(["properties", "inference"])
        .assert()
        .success()
        .stdout(predicate::str::contains("\"model_path\""))
        .stdout(predicate::str::contains("\"inference_data\""))
        .stderr(predicate::str::contains("No config file provided"));
}

// ---------------------------------------------------------------------------
// Classifiers subcommand
// ---------------------------------------------------------------------------

#[test]
fn classifiers_no_subcommand_errors() {
    // The CLI hits unreachable!() when no subcommand is given to `classifiers`
    cmd().arg("classifiers").assert().failure();
}

#[test]
fn classifiers_score_no_pin_errors() {
    cmd().args(["classifiers", "score"]).assert().failure();
}

#[test]
fn classifiers_score_nonexistent_pin_errors() {
    cmd()
        .args(["classifiers", "score", "/nonexistent/results.pin"])
        .assert()
        .failure();
}

#[test]
fn classifiers_rescore_no_config_prints_template() {
    cmd()
        .args(["classifiers", "rescore"])
        .assert()
        .success()
        .stdout(predicate::str::contains("\"train_fdr\""))
        .stdout(predicate::str::contains("\"model\""))
        .stderr(predicate::str::contains("No config file provided"));
}
