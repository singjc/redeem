use anyhow::{Context, Result};
use clap::{Arg, ArgAction, ArgMatches, Command, ValueHint};
use log::LevelFilter;
use std::path::PathBuf;

use redeem_cli::classifiers::score::score::{
    ScoreConfig, load_score_config, score_pin, write_score_output, write_score_report,
};
use redeem_cli::properties::foundation::{self, PrepareOptions};
use redeem_cli::properties::inference::inference;
use redeem_cli::properties::inference::input::PropertyInferenceConfig;
use redeem_cli::properties::train::input::PropertyTrainConfig;
use redeem_cli::properties::train::trainer;
use redeem_foundation::SplitMode;
use redeem_scoring::data_handling::RankGrouping;

fn main() -> Result<()> {
    let logger = env_logger::Builder::default()
        .filter_level(LevelFilter::Error)
        .parse_env(env_logger::Env::default().filter_or("REDEEM_LOG", "error,redeem=info"))
        .build();
    let level = logger.filter();
    redeem_progress::install_logger(logger, level)?;

    let matches = Command::new("redeem")
        .version(clap::crate_version!())
        .author("Justin Sing <justincsing@gmail.com>")
        .about("\u{1F9EA} ReDeeM CLI - Modular Deep Learning Tools for Proteomics")
        .subcommand_required(true)
        .arg_required_else_help(true)
        .arg(
            Arg::new("no_progress")
                .long("no-progress")
                .help("Disable progress bars")
                .action(ArgAction::SetTrue)
                .global(true),
        )
        .subcommand(
            Command::new("properties")
                .about("Train or run peptide property prediction models")
                .subcommand(
                    Command::new("train")
                        .about("Train a new property prediction model from scratch")
                        .arg(
                            Arg::new("config")
                                .help("Path to training configuration file (omit to print a template)")
                                .required(false)
                                .value_parser(clap::value_parser!(PathBuf))
                                .value_hint(ValueHint::FilePath),
                        )
                        .arg(
                            Arg::new("train_data")
                                .short('d')
                                .long("train_data")
                                .value_parser(clap::builder::NonEmptyStringValueParser::new())
                                .help(
                                    "Path to training data. Foundation training expects a prepared run YAML; legacy models expect their existing tabular input. Overrides the configuration file.",
                                )
                                .value_hint(ValueHint::FilePath),
                        )
                        .arg(
                            Arg::new("validation_data")
                                .short('v')
                                .long("validation_data")
                                .value_parser(clap::builder::NonEmptyStringValueParser::new())
                                .help(
                                    "Path to validation data for legacy models. Foundation training uses the prepared benchmark manifest and does not accept this option.",
                                )
                                .value_hint(ValueHint::FilePath),
                        )
                        .arg(
                            Arg::new("output_file")
                                .short('o')
                                .long("output_file")
                                .value_parser(clap::builder::NonEmptyStringValueParser::new())
                                .help(
                                    "Model output path. Foundation models use this as a checkpoint directory; legacy models write a safetensors file. \
                                     Overrides the path specified in the configuration file.",
                                )
                                .value_hint(ValueHint::FilePath),
                        )
                        .arg(
                            Arg::new("model_arch")
                                .short('m')
                                .long("model_arch")
                                .help(
                                    "Model architecture to train. \
                                     Overrides the model architecture specified in the configuration file.",
                                )
                                .value_parser([
                                    "rt_cnn_lstm",
                                    "rt_cnn_tf",
                                    "ms2_bert",
                                    "ccs_cnn_lstm",
                                    "ccs_cnn_tf",
                                    "foundation",
                                ])
                                .required(false)
                        )
                        .arg(
                            Arg::new("checkpoint_file")
                                .short('c')
                                .long("checkpoint_file")
                                .value_parser(clap::builder::NonEmptyStringValueParser::new())
                                .help(
                                    "Optional initialization checkpoint. Foundation training requires a foundation checkpoint directory; legacy behavior is unchanged.",
                                )
                                .value_hint(ValueHint::FilePath),
                        ),
                )
                .subcommand(Command::new("inference")
                    .about("Perform inference on new data using a trained model")
                    .arg(
                        Arg::new("pretrained")
                            .long("pretrained")
                            .help("Name of a known pretrained model to use instead of passing --model. Also overrides model_arch to the matching architecture. Examples: 'redeem-ccs', 'redeem-rt', 'alphapeptdeep-ccs'")
                            .value_parser(clap::builder::NonEmptyStringValueParser::new())
                            .value_hint(ValueHint::Other),
                    )
                    .arg(
                        Arg::new("config")
                            .help("Path to inference configuration file (omit to print a template)")
                            .required(false)
                            .value_parser(clap::value_parser!(PathBuf))
                            .value_hint(ValueHint::FilePath),
                    )
                    .arg(
                        Arg::new("model_path")
                            .short('m')
                            .long("model")
                            .help("Path to a trained model file, or a foundation checkpoint directory")
                            .value_parser(clap::value_parser!(PathBuf))
                            .value_hint(ValueHint::FilePath),
                    )
                    .arg(
                        Arg::new("model_arch")
                            .long("model_arch")
                            .help("Model architecture to use for inference")
                            .value_parser([
                                "rt_cnn_lstm",
                                "rt_cnn_tf",
                                "ms2_bert",
                                "ccs_cnn_lstm",
                                "ccs_cnn_tf",
                                "foundation",
                            ]),
                    )
                    .arg(
                        Arg::new("inference_data")
                            .short('d')
                            .long("inference_data")
                            .help("Input data path. Foundation inference expects a prepared run YAML; legacy models expect TSV/CSV.")
                            .value_parser(clap::value_parser!(PathBuf))
                            .value_hint(ValueHint::FilePath),
                    )
                    .arg(
                        Arg::new("output_file")
                            .short('o')
                            .long("output_file")
                            .help("Path to the output file for predictions (*.tsv or *.csv)")
                            .value_parser(clap::value_parser!(PathBuf))
                            .value_hint(ValueHint::FilePath),
                    )
                    .arg(
                        Arg::new("foundation_partition")
                            .long("partition")
                            .help("Foundation benchmark partition to infer: train or validation. Test stays closed.")
                            .value_parser(["train", "validation"]),
                    )
                )
                .subcommand(
                    Command::new("prepare")
                        .about("Build a benchmark manifest (train/validation/test split) from a prepared-run YAML")
                        .arg(
                            Arg::new("run_yaml")
                                .help("Path to the prepared-run YAML (its `corpus:` block is materialized)")
                                .required(true)
                                .value_parser(clap::value_parser!(PathBuf))
                                .value_hint(ValueHint::FilePath),
                        )
                        .arg(
                            Arg::new("output")
                                .short('o')
                                .long("output")
                                .help("Path to write the benchmark manifest TSV")
                                .required(true)
                                .value_parser(clap::value_parser!(PathBuf))
                                .value_hint(ValueHint::FilePath),
                        )
                        .arg(
                            Arg::new("split_mode")
                                .long("split-mode")
                                .help("Identity boundary kept disjoint across partitions")
                                .value_parser([
                                    "sequence",
                                    "peptidoform",
                                    "run",
                                    "instrument",
                                    "modification-signature",
                                    "modification-family",
                                ])
                                .default_value("sequence"),
                        )
                        .arg(
                            Arg::new("validation_fraction")
                                .long("validation-fraction")
                                .help("Target fraction of records for validation")
                                .value_parser(clap::value_parser!(f64))
                                .default_value("0.1"),
                        )
                        .arg(
                            Arg::new("test_fraction")
                                .long("test-fraction")
                                .help("Target fraction of records for the closed test partition")
                                .value_parser(clap::value_parser!(f64))
                                .default_value("0.1"),
                        )
                        .arg(
                            Arg::new("seed")
                                .long("seed")
                                .help("Stable seed mixed into group hashing")
                                .value_parser(clap::value_parser!(u64))
                                .default_value("20260831"),
                        )
                        .arg(
                            Arg::new("modified_only")
                                .long("modified-only")
                                .help("Restrict the benchmark selection to modified peptidoforms")
                                .action(ArgAction::SetTrue),
                        ),
                ),
        )
        .subcommand(
            Command::new("identify")
                .about("Identify grouped MS2 spectra using the frozen practical identifier")
                .arg(
                    Arg::new("catalog")
                        .long("catalog")
                        .help("Identifier candidate catalog YAML")
                        .required(true)
                        .value_parser(clap::value_parser!(PathBuf))
                        .value_hint(ValueHint::FilePath),
                )
                .arg(
                    Arg::new("spectra")
                        .long("spectra")
                        .help("Observed centroid peak TSV grouped by query_id")
                        .required(true)
                        .value_parser(clap::value_parser!(PathBuf))
                        .value_hint(ValueHint::FilePath),
                )
                .arg(
                    Arg::new("output_hits")
                        .long("output-hits")
                        .help("Output ranked identification hits TSV")
                        .required(true)
                        .value_parser(clap::value_parser!(PathBuf))
                        .value_hint(ValueHint::FilePath),
                )
                .arg(
                    Arg::new("output_summary")
                        .long("output-summary")
                        .help("Output identifier summary TSV")
                        .required(true)
                        .value_parser(clap::value_parser!(PathBuf))
                        .value_hint(ValueHint::FilePath),
                ),
        )
        .subcommand(
            Command::new("classifiers")
                .about("Run classification tools such as rescoring")
                .subcommand(
                    Command::new("rescore")
                        .about("Run rescoring tool with specified configuration")
                        .arg(
                            Arg::new("config")
                                .help("Path to classifier configuration file (omit to print a template)")
                                .required(false)
                                .value_parser(clap::value_parser!(PathBuf))
                                .value_hint(ValueHint::FilePath),
                        ),
                )
                .subcommand(
                    Command::new("score")
                        .about("Score a Percolator .pin file with the semi-supervised classifier")
                        .arg(
                            Arg::new("pin")
                                .help("Path to the Percolator .pin input file")
                                .required(true)
                                .value_parser(clap::value_parser!(PathBuf))
                                .value_hint(ValueHint::FilePath),
                        )
                        .arg(
                            Arg::new("output_file")
                                .short('o')
                                .long("output")
                                .help("Path to write the scored PIN output (TSV). Defaults to stdout.")
                                .value_parser(clap::value_parser!(PathBuf))
                                .value_hint(ValueHint::FilePath),
                        )
                        .arg(
                            Arg::new("rank_grouping")
                                .long("rank-grouping")
                                .help("Grouping strategy for rank inference/deduplication.")
                                .value_parser(["percolator", "spec-id"])
                                .value_hint(ValueHint::Other),
                        )
                        .arg(
                            Arg::new("model_type")
                                .long("model-type")
                                .help("Override the model type from the JSON config.")
                                .value_parser(["svm", "lda"])
                                .value_hint(ValueHint::Other),
                        )
                        .arg(
                            Arg::new("no_report")
                                .long("no-report")
                                .help("Disable HTML report generation.")
                                .action(ArgAction::SetTrue),
                        )
                        .arg(
                            Arg::new("deduplicate")
                                .long("dedup")
                                .help("Deduplicate PSMs in the final output by grouping.")
                                .action(ArgAction::SetTrue),
                        )
                        .arg(
                            Arg::new("config")
                                .help("Path to classifier JSON configuration file")
                                .required(false)
                                .value_parser(clap::value_parser!(PathBuf))
                                .value_hint(ValueHint::FilePath),
                        ),
                )
        )
        .help_template(
            "{usage-heading} {usage}\n\n\
             {about-with-newline}\n\
             Written by {author-with-newline}Version {version}\n\n\
             {all-args}{after-help}",
        )
        .get_matches();

    let no_progress = matches.get_flag("no_progress");
    redeem_progress::set_enabled(!no_progress);
    match matches.subcommand() {
        Some(("properties", sub_m)) => handle_properties(sub_m),
        Some(("identify", sub_m)) => handle_identifier(sub_m),
        Some(("classifiers", sub_m)) => handle_classifiers(sub_m),
        _ => unreachable!("Subcommand is required by CLI configuration"),
    }
}

fn handle_identifier(matches: &ArgMatches) -> Result<()> {
    // Reuse the parity-verified streaming executable; do not duplicate scientific scoring.
    let program = std::env::current_exe()
        .context("locate redeem executable")?
        .with_file_name("foundation_identify_stream");
    if !program.is_file() {
        anyhow::bail!(
            "identifier executable is missing: {}; install foundation_identify_stream alongside redeem",
            program.display()
        );
    }
    let status = std::process::Command::new(&program)
        .arg("identify-stream")
        .arg("--catalog")
        .arg(
            matches
                .get_one::<PathBuf>("catalog")
                .expect("required by clap"),
        )
        .arg("--spectra")
        .arg(
            matches
                .get_one::<PathBuf>("spectra")
                .expect("required by clap"),
        )
        .arg("--output-hits")
        .arg(
            matches
                .get_one::<PathBuf>("output_hits")
                .expect("required by clap"),
        )
        .arg("--output-summary")
        .arg(
            matches
                .get_one::<PathBuf>("output_summary")
                .expect("required by clap"),
        )
        .status()
        .with_context(|| format!("execute {}", program.display()))?;
    if !status.success() {
        anyhow::bail!("identifier subprocess failed with status {status}");
    }
    Ok(())
}

fn handle_properties(matches: &ArgMatches) -> Result<()> {
    match matches.subcommand() {
        Some(("train", train_matches)) => {
            let config_path: Option<&PathBuf> = train_matches.get_one("config");

            if config_path.is_none() {
                let default = PropertyTrainConfig::default();
                let json = serde_json::to_string_pretty(&default)
                    .expect("failed to serialize default config");
                eprintln!(
                    "\n\u{2139}\u{fe0f}  No config file provided.\n\n\
                     Save the following JSON template to a file (e.g. train_config.json),\n\
                     fill in the fields, and re-run:\n\n\
                       redeem properties train train_config.json\n"
                );
                println!("{}", json);
                std::process::exit(0);
            }

            let config_path = config_path.unwrap();
            log::info!(
                "[ReDeeM::Properties] Training from config: {:?}",
                config_path
            );

            let params: PropertyTrainConfig =
                PropertyTrainConfig::from_arguments(config_path, train_matches)?;
            if !params.progress {
                redeem_progress::set_enabled(false);
            }

            match trainer::run_training(&params) {
                Ok(_) => Ok(()),
                Err(e) => {
                    log::error!("Training failed: {:#}", e);
                    std::process::exit(1)
                }
            }
        }
        Some(("inference", inference_matches)) => {
            let config_path: Option<&PathBuf> = inference_matches.get_one("config");

            if config_path.is_none() {
                let default = PropertyInferenceConfig::default();
                let json = serde_json::to_string_pretty(&default)
                    .expect("failed to serialize default config");
                eprintln!(
                    "\n\u{2139}\u{fe0f}  No config file provided.\n\n\
                     Save the following JSON template to a file (e.g. inference_config.json),\n\
                     fill in the fields, and re-run:\n\n\
                       redeem properties inference inference_config.json\n"
                );
                println!("{}", json);
                std::process::exit(0);
            }

            let config_path = config_path.unwrap();
            log::info!(
                "[ReDeeM::Properties] Inference using config: {:?}",
                config_path
            );

            let params: PropertyInferenceConfig =
                PropertyInferenceConfig::from_arguments(config_path, inference_matches)?;
            if !params.progress {
                redeem_progress::set_enabled(false);
            }

            match inference::run_inference(&params) {
                Ok(_) => Ok(()),
                Err(e) => {
                    log::error!("Inference failed: {:#}", e);
                    std::process::exit(1)
                }
            }
        }
        Some(("prepare", prepare_matches)) => {
            let run_yaml: &PathBuf = prepare_matches
                .get_one("run_yaml")
                .expect("run_yaml is required");
            let output: &PathBuf = prepare_matches
                .get_one("output")
                .expect("output is required");
            let split_mode = match prepare_matches
                .get_one::<String>("split_mode")
                .map(String::as_str)
                .unwrap_or("sequence")
            {
                "sequence" => SplitMode::Sequence,
                "peptidoform" => SplitMode::Peptidoform,
                "run" => SplitMode::Run,
                "instrument" => SplitMode::Instrument,
                "modification-signature" => SplitMode::ModificationSignature,
                "modification-family" => SplitMode::ModificationFamily,
                other => unreachable!("clap restricts split-mode values: {other}"),
            };
            let options = PrepareOptions {
                run_yaml: run_yaml
                    .to_str()
                    .context("run_yaml path is not valid UTF-8")?,
                output: output.to_str().context("output path is not valid UTF-8")?,
                split_mode,
                validation_fraction: *prepare_matches
                    .get_one::<f64>("validation_fraction")
                    .expect("validation_fraction has a default"),
                test_fraction: *prepare_matches
                    .get_one::<f64>("test_fraction")
                    .expect("test_fraction has a default"),
                seed: *prepare_matches
                    .get_one::<u64>("seed")
                    .expect("seed has a default"),
                modified_only: prepare_matches.get_flag("modified_only"),
            };
            match foundation::run_prepare(&options) {
                Ok(_) => Ok(()),
                Err(e) => {
                    log::error!("Prepare failed: {:#}", e);
                    std::process::exit(1)
                }
            }
        }
        _ => unreachable!(),
    }
}

fn handle_classifiers(matches: &ArgMatches) -> Result<()> {
    match matches.subcommand() {
        Some(("rescore", rescore_matches)) => {
            let config_path: Option<&PathBuf> = rescore_matches.get_one("config");

            if config_path.is_none() {
                let default = ScoreConfig::default();
                let json = serde_json::to_string_pretty(&default)
                    .expect("failed to serialize default config");
                eprintln!(
                    "\n\u{2139}\u{fe0f}  No config file provided.\n\n\
                     Save the following JSON template to a file (e.g. rescore_config.json),\n\
                     fill in the fields, and re-run:\n\n\
                       redeem classifiers rescore rescore_config.json\n"
                );
                println!("{}", json);
                std::process::exit(0);
            }

            let config_path = config_path.unwrap();
            println!(
                "[ReDeeM::Classifiers] Rescoring using config: {:?}",
                config_path
            );
            // Call your classifier logic using config_path
            Ok(())
        }
        Some(("score", score_matches)) => {
            let pin_path: &PathBuf = score_matches.get_one("pin").unwrap();
            let output_path: Option<&PathBuf> = score_matches.get_one("output_file");
            eprintln!("[ReDeeM::Classifiers] Scoring PIN file: {:?}", pin_path);

            let mut config = if let Some(config_path) = score_matches.get_one::<PathBuf>("config") {
                eprintln!("[ReDeeM::Classifiers] Using config: {:?}", config_path);
                load_score_config(config_path)?
            } else {
                let default_config = ScoreConfig::default();
                eprintln!("[ReDeeM::Classifiers] No config provided; using defaults.");
                default_config
            };

            if let Some(grouping) = score_matches.get_one::<String>("rank_grouping") {
                config.rank_grouping = match grouping.as_str() {
                    "percolator" => RankGrouping::Percolator,
                    "spec-id" => RankGrouping::SpecId,
                    _ => config.rank_grouping,
                };
            }

            if let Some(model_type) = score_matches.get_one::<String>("model_type") {
                config.model_type = model_type.clone();
            }

            if score_matches.get_flag("deduplicate") {
                config.deduplicate = true;
            }

            if score_matches.get_one::<PathBuf>("config").is_none() {
                let default_json = serde_json::to_string_pretty(&config).unwrap_or_default();
                eprintln!("[ReDeeM::Classifiers] Default config:\n{}", default_json);
            }

            let result = score_pin(pin_path, &config)?;
            write_score_output(pin_path, &result, output_path)?;
            if !score_matches.get_flag("no_report") {
                write_score_report(
                    &result,
                    &PathBuf::from(format!("redeem_score_{}.html", config.model_type)),
                )?;
            }
            eprintln!(
                "[ReDeeM::Classifiers] Completed scoring {} PSMs.",
                result.predictions.as_slice().len()
            );
            Ok(())
        }
        _ => unreachable!(),
    }
}
