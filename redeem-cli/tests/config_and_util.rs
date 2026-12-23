//! Integration tests for CLI config parsing, util helpers, and score config.

use clap::{Arg, Command};
use std::ffi::OsString;
use std::path::PathBuf;
use std::sync::{LazyLock, Mutex};

use redeem_cli::classifiers::score::score::ScoreConfig;
use redeem_cli::properties::inference::input::PropertyInferenceConfig;
use redeem_cli::properties::train::input::PropertyTrainConfig;
use redeem_cli::properties::util::validate_tsv_or_csv_file;

static PRETRAINED_ENV_LOCK: LazyLock<Mutex<()>> = LazyLock::new(|| Mutex::new(()));

struct EnvVarGuard {
    key: &'static str,
    original: Option<OsString>,
}

impl EnvVarGuard {
    fn set(key: &'static str, value: &std::path::Path) -> Self {
        let original = std::env::var_os(key);
        unsafe {
            std::env::set_var(key, value);
        }
        Self { key, original }
    }
}

impl Drop for EnvVarGuard {
    fn drop(&mut self) {
        match &self.original {
            Some(value) => unsafe {
                std::env::set_var(self.key, value);
            },
            None => unsafe {
                std::env::remove_var(self.key);
            },
        }
    }
}

// ---------------------------------------------------------------------------
// validate_tsv_or_csv_file
// ---------------------------------------------------------------------------

#[test]
fn validate_tsv_file_exists() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("data.tsv");
    std::fs::File::create(&path).unwrap();
    assert!(validate_tsv_or_csv_file(path.to_str().unwrap()).is_ok());
}

#[test]
fn validate_csv_file_exists() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("data.csv");
    std::fs::File::create(&path).unwrap();
    assert!(validate_tsv_or_csv_file(path.to_str().unwrap()).is_ok());
}

#[test]
fn validate_wrong_extension_errors() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("data.txt");
    std::fs::File::create(&path).unwrap();
    assert!(validate_tsv_or_csv_file(path.to_str().unwrap()).is_err());
}

#[test]
fn validate_nonexistent_file_errors() {
    assert!(validate_tsv_or_csv_file("/nonexistent/path/data.tsv").is_err());
}

// ---------------------------------------------------------------------------
// ScoreConfig defaults & serialization
// ---------------------------------------------------------------------------

#[test]
fn score_config_default_values() {
    let cfg = ScoreConfig::default();
    assert!(cfg.train_fdr > 0.0);
    assert!(cfg.max_iterations > 0);
    assert!(!cfg.deduplicate);
    assert!(cfg.scale_features);
    assert!(!cfg.normalize_scores);
}

#[test]
fn score_config_serializes_to_json() {
    let cfg = ScoreConfig::default();
    let json = serde_json::to_string_pretty(&cfg).unwrap();
    assert!(json.contains("train_fdr"));
    assert!(json.contains("max_iterations"));
}

#[test]
fn score_config_round_trips_json() {
    let cfg = ScoreConfig::default();
    let json = serde_json::to_string(&cfg).unwrap();
    let cfg2: ScoreConfig = serde_json::from_str(&json).unwrap();
    assert!((cfg.train_fdr - cfg2.train_fdr).abs() < 1e-6);
    assert_eq!(cfg.max_iterations, cfg2.max_iterations);
}

#[test]
fn score_config_loads_from_file() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("score_config.json");
    let json = serde_json::to_string_pretty(&ScoreConfig::default()).unwrap();
    std::fs::write(&path, json).unwrap();

    let loaded: ScoreConfig =
        serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    assert!(loaded.train_fdr > 0.0);
}

#[test]
fn score_config_with_removed_gbdt_model_loads_as_default_svm() {
    let json =
        r#"{"model":{"model_type":{"GBDT":{"max_depth":6,"num_boost_round":3,"debug":false}}}}"#;
    let cfg: ScoreConfig = serde_json::from_str(json).unwrap();
    assert_eq!(cfg.model["model_type"]["GBDT"]["max_depth"], 6);
    assert_eq!(cfg.model_type, ScoreConfig::default().model_type);
}

// ---------------------------------------------------------------------------
// PropertyTrainConfig defaults & serialization
// ---------------------------------------------------------------------------

#[test]
fn train_config_default_values() {
    use redeem_cli::properties::train::input::PropertyTrainConfig;
    let cfg = PropertyTrainConfig::default();
    assert!(!cfg.train_data.is_empty() || cfg.train_data.is_empty()); // exists
    assert!(cfg.learning_rate > 0.0);
    assert!(cfg.epochs > 0);
    assert!(cfg.batch_size > 0);
    assert_eq!(cfg.model_arch, "rt_cnn_tf");
}

#[test]
fn train_config_serializes() {
    use redeem_cli::properties::train::input::PropertyTrainConfig;
    let cfg = PropertyTrainConfig::default();
    let json = serde_json::to_string(&cfg).unwrap();
    assert!(json.contains("model_arch"));
    assert!(json.contains("learning_rate"));
}

// ---------------------------------------------------------------------------
// PropertyInferenceConfig defaults & serialization
// ---------------------------------------------------------------------------

#[test]
fn inference_config_default_values() {
    use redeem_cli::properties::inference::input::PropertyInferenceConfig;
    let cfg = PropertyInferenceConfig::default();
    assert_eq!(cfg.model_arch, "rt_cnn_tf");
    assert_eq!(cfg.device, "cpu");
    assert_eq!(cfg.foundation_partition, "validation");
    assert_eq!(cfg.foundation_max_records, None);
    assert!(!cfg.foundation_spectra_only);
    assert!(cfg.batch_size > 0);
}

#[test]
fn inference_config_serializes() {
    let cfg = PropertyInferenceConfig::default();
    let json = serde_json::to_string(&cfg).unwrap();
    assert!(json.contains("model_arch"));
    assert!(json.contains("batch_size"));
    assert!(json.contains("foundation_partition"));
    assert!(json.contains("foundation_max_records"));
    assert!(json.contains("foundation_spectra_only"));
}

#[test]
fn inference_config_accepts_pathbuf_cli_overrides() {
    let dir = tempfile::tempdir().unwrap();
    let config_path = dir.path().join("inference_config.json");
    std::fs::write(&config_path, "{}").unwrap();

    let model_path = dir.path().join("model.safetensors");
    let inference_data = dir.path().join("input.csv");
    let output_file = dir.path().join("predictions.csv");
    std::fs::File::create(&inference_data).unwrap();

    let matches = Command::new("redeem")
        .arg(Arg::new("pretrained").long("pretrained"))
        .arg(
            Arg::new("model_path")
                .short('m')
                .long("model")
                .value_parser(clap::value_parser!(PathBuf)),
        )
        .arg(
            Arg::new("inference_data")
                .short('d')
                .long("inference_data")
                .value_parser(clap::value_parser!(PathBuf)),
        )
        .arg(
            Arg::new("output_file")
                .short('o')
                .long("output_file")
                .value_parser(clap::value_parser!(PathBuf)),
        )
        .try_get_matches_from([
            "redeem",
            "--model",
            model_path.to_str().unwrap(),
            "--inference_data",
            inference_data.to_str().unwrap(),
            "--output_file",
            output_file.to_str().unwrap(),
        ])
        .unwrap();

    let config = PropertyInferenceConfig::from_arguments(&config_path, &matches).unwrap();

    assert_eq!(config.model_path, model_path.to_string_lossy());
    assert_eq!(config.inference_data, inference_data.to_string_lossy());
    assert_eq!(config.output_file, output_file.to_string_lossy());
}

#[test]
fn inference_config_pretrained_overrides_model_arch() {
    let _guard = PRETRAINED_ENV_LOCK.lock().unwrap();
    let dir = tempfile::tempdir().unwrap();
    let pretrained_root = dir.path().join("pretrained");
    let pretrained_model = pretrained_root.join("alphapeptdeep/generic/rt.pth");
    std::fs::create_dir_all(pretrained_model.parent().unwrap()).unwrap();
    std::fs::write(&pretrained_model, b"fake model weights").unwrap();
    let _env_guard = EnvVarGuard::set("REDEEM_PRETRAINED_MODELS_DIR", &pretrained_root);

    let config_path = dir.path().join("inference_config.json");
    std::fs::write(
        &config_path,
        r#"{"model_arch":"rt_cnn_tf","inference_data":"ignored.csv"}"#,
    )
    .unwrap();

    let inference_data = dir.path().join("input.csv");
    std::fs::File::create(&inference_data).unwrap();

    let matches = Command::new("redeem")
        .arg(Arg::new("pretrained").long("pretrained"))
        .arg(
            Arg::new("model_path")
                .short('m')
                .long("model")
                .value_parser(clap::value_parser!(PathBuf)),
        )
        .arg(
            Arg::new("inference_data")
                .short('d')
                .long("inference_data")
                .value_parser(clap::value_parser!(PathBuf)),
        )
        .arg(
            Arg::new("output_file")
                .short('o')
                .long("output_file")
                .value_parser(clap::value_parser!(PathBuf)),
        )
        .try_get_matches_from([
            "redeem",
            "--pretrained",
            "alphapeptdeep-rt",
            "--inference_data",
            inference_data.to_str().unwrap(),
        ])
        .unwrap();

    let config = PropertyInferenceConfig::from_arguments(&config_path, &matches).unwrap();

    assert_eq!(config.model_arch, "rt_cnn_lstm");
    assert!(config.model_path.ends_with("rt.pth"));
    assert_eq!(config.inference_data, inference_data.to_string_lossy());
}

#[test]
fn foundation_inference_accepts_prepared_run_yaml() {
    let dir = tempfile::tempdir().unwrap();
    let config_path = dir.path().join("foundation_inference.json");
    let run_yaml = dir.path().join("prepared_run.yaml");
    std::fs::write(&run_yaml, "corpus: {}\nbenchmark_manifest: benchmark.tsv\n").unwrap();
    std::fs::write(
        &config_path,
        format!(
            r#"{{"model_arch":"foundation","inference_data":"{}"}}"#,
            run_yaml.display()
        ),
    )
    .unwrap();

    let matches = Command::new("redeem")
        .arg(Arg::new("pretrained").long("pretrained"))
        .arg(
            Arg::new("model_path")
                .long("model")
                .value_parser(clap::value_parser!(PathBuf)),
        )
        .arg(Arg::new("model_arch").long("model_arch"))
        .arg(
            Arg::new("inference_data")
                .long("inference_data")
                .value_parser(clap::value_parser!(PathBuf)),
        )
        .arg(
            Arg::new("output_file")
                .long("output_file")
                .value_parser(clap::value_parser!(PathBuf)),
        )
        .try_get_matches_from(["redeem"])
        .unwrap();

    let config = PropertyInferenceConfig::from_arguments(&config_path, &matches).unwrap();
    assert_eq!(config.model_arch, "foundation");
    assert_eq!(config.inference_data, run_yaml.to_string_lossy());
}

#[test]
fn foundation_training_config_accepts_bounded_smoke_overrides() {
    let dir = tempfile::tempdir().unwrap();
    let config_path = dir.path().join("foundation_train.json");
    std::fs::write(
        &config_path,
        r#"{
          "model_arch": "foundation",
          "train_data": "prepared_run.yaml",
          "output_file": "foundation_model",
          "device": "cpu",
          "foundation": {
            "strategy": "research_curriculum",
            "warmup_steps": 500,
            "min_learning_rate_ratio": 0.10,
            "max_gradient_norm": 1.0,
            "batch_size": 8,
            "epochs": 2,
            "max_train_batches_per_epoch": 3,
            "max_validation_batches": 2
          }
        }"#,
    )
    .unwrap();

    let matches = Command::new("redeem")
        .arg(Arg::new("train_data").long("train_data"))
        .arg(Arg::new("validation_data").long("validation_data"))
        .arg(Arg::new("output_file").long("output_file"))
        .arg(Arg::new("model_arch").long("model_arch"))
        .arg(Arg::new("checkpoint_file").long("checkpoint_file"))
        .try_get_matches_from(["redeem"])
        .unwrap();

    let config = PropertyTrainConfig::from_arguments(&config_path, &matches).unwrap();
    let foundation = config.foundation.unwrap();
    assert_eq!(config.model_arch, "foundation");
    assert_eq!(foundation.batch_size, 8);
    assert_eq!(foundation.epochs, 2);
    assert_eq!(foundation.max_train_batches_per_epoch, Some(3));
    assert_eq!(foundation.max_validation_batches, Some(2));
    assert_eq!(foundation.inverse_evaluation_records, 256);
    assert_eq!(foundation.generation_evaluation_records, 16);
    assert!(foundation.inverse_weight > 0.0);
    assert!(foundation.cross_modal_alignment_weight > 0.0);
    assert_eq!(
        foundation.strategy,
        redeem_foundation::TrainingStrategy::ResearchCurriculum
    );
    assert_eq!(foundation.warmup_steps, 500);
    assert_eq!(foundation.min_learning_rate_ratio, 0.10);
    assert_eq!(foundation.max_gradient_norm, Some(1.0));
}

#[test]
fn foundation_training_config_legacy_json_defaults_to_joint() {
    use redeem_foundation::{TrainingConfig, TrainingStrategy};

    // Missing strategy/schedule fields must keep pre-curriculum runs reproducible.
    let config: TrainingConfig = serde_json::from_str(r#"{"batch_size": 8, "epochs": 2}"#).unwrap();
    assert_eq!(config.strategy, TrainingStrategy::Joint);
    assert_eq!(config.warmup_steps, 0);
    assert_eq!(config.min_learning_rate_ratio, 1.0);
    assert_eq!(config.max_gradient_norm, None);
}

#[test]
fn foundation_training_new_default_selects_research_curriculum() {
    use redeem_foundation::{TrainingConfig, TrainingStrategy};

    // New Rust defaults intentionally differ from legacy JSON missing-field defaults.
    let config = TrainingConfig::default();
    assert_eq!(config.strategy, TrainingStrategy::ResearchCurriculum);
    assert_eq!(config.warmup_steps, 500);
    assert_eq!(config.min_learning_rate_ratio, 0.10);
    assert_eq!(config.max_gradient_norm, Some(1.0));
}

// ---------------------------------------------------------------------------
// PropertyTrainConfig: explicit `foundation` block must fail closed
// ---------------------------------------------------------------------------

fn train_matches(args: &[&str]) -> clap::ArgMatches {
    let mut argv = vec!["redeem"];
    argv.extend_from_slice(args);
    Command::new("redeem")
        .arg(Arg::new("train_data").long("train_data"))
        .arg(Arg::new("validation_data").long("validation_data"))
        .arg(Arg::new("output_file").long("output_file"))
        .arg(Arg::new("model_arch").long("model_arch"))
        .arg(Arg::new("checkpoint_file").long("checkpoint_file"))
        .try_get_matches_from(argv)
        .unwrap()
}

fn write_train_config(dir: &tempfile::TempDir, foundation: Option<&str>) -> PathBuf {
    let foundation_field = foundation
        .map(|block| format!(",\n  \"foundation\": {block}"))
        .unwrap_or_default();
    let path = dir.path().join("train.json");
    std::fs::write(
        &path,
        format!(
            "{{\n  \"model_arch\": \"foundation\",\n  \"train_data\": \"prepared_run.yaml\",\n  \"output_file\": \"foundation_model\"{foundation_field}\n}}"
        ),
    )
    .unwrap();
    path
}

#[test]
fn foundation_training_config_rejects_malformed_explicit_block() {
    let cases = [
        // Wrong field type.
        r#"{"batch_size": "eight", "epochs": 2}"#,
        // Unknown enum variant.
        r#"{"strategy": "not_a_strategy"}"#,
        // Negative value for an unsigned field.
        r#"{"epochs": -1}"#,
        // Not an object at all.
        r#""research_curriculum""#,
        r#"[]"#,
        r#"[8, 2]"#,
        "42",
    ];
    for block in cases {
        let dir = tempfile::tempdir().unwrap();
        let config_path = write_train_config(&dir, Some(block));
        let matches = train_matches(&["--model_arch", "foundation"]);
        let err = PropertyTrainConfig::from_arguments(&config_path, &matches).expect_err(&format!(
            "malformed foundation block must be rejected: {block}"
        ));
        let message = format!("{err:#}");
        assert!(
            message.contains("Invalid 'foundation' training config"),
            "unexpected error for {block}: {message}"
        );
    }
}

#[test]
fn foundation_training_config_rejects_malformed_block_even_with_cli_overrides() {
    // CLI overrides are applied after parsing; they must not mask a bad config block.
    let dir = tempfile::tempdir().unwrap();
    let config_path = write_train_config(&dir, Some(r#"{"learning_rate": "fast"}"#));
    let matches = train_matches(&[
        "--model_arch",
        "rt_cnn_tf",
        "--train_data",
        "other.yaml",
        "--output_file",
        "elsewhere",
    ]);
    assert!(PropertyTrainConfig::from_arguments(&config_path, &matches).is_err());
}

#[test]
fn foundation_training_config_omitted_block_keeps_default() {
    let dir = tempfile::tempdir().unwrap();
    let config_path = write_train_config(&dir, None);
    let matches = train_matches(&["--model_arch", "foundation"]);
    let config = PropertyTrainConfig::from_arguments(&config_path, &matches).unwrap();
    assert_eq!(config.model_arch, "foundation");
    assert!(config.foundation.is_none());
}

#[test]
fn foundation_training_config_null_block_keeps_default() {
    let dir = tempfile::tempdir().unwrap();
    let config_path = write_train_config(&dir, Some("null"));
    let matches = train_matches(&[]);
    let config = PropertyTrainConfig::from_arguments(&config_path, &matches).unwrap();
    assert!(config.foundation.is_none());
}

#[test]
fn foundation_training_config_empty_block_uses_legacy_field_defaults() {
    use redeem_foundation::TrainingStrategy;

    let dir = tempfile::tempdir().unwrap();
    let config_path = write_train_config(&dir, Some("{}"));
    let matches = train_matches(&[]);
    let config = PropertyTrainConfig::from_arguments(&config_path, &matches).unwrap();
    let foundation = config.foundation.expect("explicit empty block is Some");
    assert_eq!(foundation.strategy, TrainingStrategy::Joint);
}

#[test]
fn train_config_invalid_non_foundation_field_still_falls_back() {
    // Only the explicit foundation block fails closed; other fields keep the
    // historical warn-and-default behavior.
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("train.json");
    std::fs::write(&path, r#"{"train_data": "d.tsv", "batch_size": "big"}"#).unwrap();
    let config = PropertyTrainConfig::from_arguments(&path, &train_matches(&[])).unwrap();
    assert_eq!(config.batch_size, PropertyTrainConfig::default().batch_size);
}
