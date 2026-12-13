use anyhow::{Context, Result};
use clap::{Arg, ArgAction, ArgMatches, Command, ValueHint};
use log::LevelFilter;
use std::path::PathBuf;
use std::str::FromStr;

use redeem_classifiers::config::ModelType;
use redeem_classifiers::data_handling::RankGrouping;
use redeem_cli::classifiers::score::score::{
    ScoreConfig, load_score_config, score_pin, write_score_output, write_score_report,
};
use redeem_cli::properties::inference::inference;
use redeem_cli::properties::inference::input::PropertyInferenceConfig;
use redeem_cli::properties::train::input::PropertyTrainConfig;
use redeem_cli::properties::train::trainer;

fn main() -> Result<()> {
    env_logger::Builder::default()
        .filter_level(LevelFilter::Error)
        .parse_env(env_logger::Env::default().filter_or("REDEEM_LOG", "error,redeem=info"))
        .init();

    let matches = Command::new("redeem")
        .version(clap::crate_version!())
        .author("Justin Sing <justincsing@gmail.com>")
        .about("\u{1F9EA} ReDeeM CLI - Modular Deep Learning Tools for Proteomics")
        .subcommand_required(true)
        .arg_required_else_help(true)
        .subcommand(
            Command::new("trace")
                .about("Inspect and bring up the trace signal model data path")
                .subcommand(
                    Command::new("inspect")
                        .arg(Arg::new("dump").required(true).value_parser(clap::value_parser!(PathBuf)))
                )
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
                                .value_parser(["gbdt", "xgboost", "svm"])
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
        .subcommand(
            Command::new("tracescore")
                .about("Train, evaluate, or export the TraceScore model")
                .subcommand(
                    Command::new("train")
                        .about("Train on consensus-labelled OpenDIA trace dumps")
                        .arg(Arg::new("manifest").long("manifest").required(true).num_args(1..).value_parser(clap::value_parser!(PathBuf)))
                        .arg(Arg::new("out").long("out").required(true).value_parser(clap::value_parser!(PathBuf)))
                        .arg(Arg::new("epochs").long("epochs").value_parser(clap::value_parser!(usize)))
                        .arg(Arg::new("batch").long("batch").value_parser(clap::value_parser!(usize)))
                        .arg(Arg::new("lr").long("lr").value_parser(clap::value_parser!(f64)))
                        .arg(Arg::new("seed").long("seed").value_parser(clap::value_parser!(u64)))
                        .arg(Arg::new("arch").long("arch").value_parser(["small", "tiny", "base"]).help("Architecture: small (default), tiny (about 3x cheaper inference) or base (about 13x the cost)"))
                        .arg(Arg::new("drop_scalar").long("drop-scalar").value_delimiter(',').action(clap::ArgAction::Append).help("Window scalars to hide from the model, for example rt_error"))
                        .arg(Arg::new("extra_scalar").long("extra-scalar").value_delimiter(',').action(clap::ArgAction::Append).help("Labels TSV columns given to the model as scalars, for example network_score"))
                        .arg(Arg::new("objective").long("objective").value_parser(["window", "bag"]).help("window (default): BCE per labelled window plus listwise. bag: target versus decoy precursors scored by their best window, plus in-bag listwise"))
                        .arg(Arg::new("fill_gaps").long("fill-gaps").action(clap::ArgAction::SetTrue).help("Interpolate RT bins that no spectrum reached")),
                )
                .subcommand(
                    Command::new("eval")
                        .about("Write per-window predictions for the runs of manifests")
                        .arg(Arg::new("model").long("model").required(true).value_parser(clap::value_parser!(PathBuf)))
                        .arg(Arg::new("manifest").long("manifest").required(true).num_args(1..).value_parser(clap::value_parser!(PathBuf)))
                        .arg(Arg::new("out").long("out").required(true).value_parser(clap::value_parser!(PathBuf))),
                )
                .subcommand(
                    Command::new("export")
                        .about("Export a checkpoint as the OpenDIA ONNX graph")
                        .arg(Arg::new("model").long("model").required(true).value_parser(clap::value_parser!(PathBuf)))
                        .arg(Arg::new("out").long("out").required(true).value_parser(clap::value_parser!(PathBuf))),
                )
        )
        .help_template(
            "{usage-heading} {usage}\n\n\
             {about-with-newline}\n\
             Written by {author-with-newline}Version {version}\n\n\
             {all-args}{after-help}",
        )
        .get_matches();

    match matches.subcommand() {
        Some(("tracescore", sub_m)) => handle_tracescore(sub_m),
        Some(("properties", sub_m)) => handle_properties(sub_m),
        Some(("identify", sub_m)) => handle_identifier(sub_m),
        Some(("classifiers", sub_m)) => handle_classifiers(sub_m),
        _ => unreachable!("Subcommand is required by CLI configuration"),
    }
}

fn handle_tracescore(matches: &ArgMatches) -> Result<()> {
    match matches.subcommand() {
        Some(("train", m)) => redeem_cli::tracescore::train::run(m),
        Some(("eval", m)) => redeem_cli::tracescore::eval::run(m),
        Some(("export", m)) => redeem_cli::tracescore::export::run(m),
        _ => anyhow::bail!("tracescore train, eval, or export is required"),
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

            match inference::run_inference(&params) {
                Ok(_) => Ok(()),
                Err(e) => {
                    log::error!("Inference failed: {:#}", e);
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
                config.model.model_type =
                    ModelType::from_str(model_type).map_err(anyhow::Error::msg)?;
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
                let report_name = format!(
                    "redeem_score_{}.html",
                    model_type_name(&config.model.model_type)
                );
                write_score_report(&result, &PathBuf::from(report_name))?;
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

fn model_type_name(model_type: &ModelType) -> &'static str {
    match model_type {
        ModelType::GBDT { .. } => "gbdt",
        #[cfg(feature = "xgboost")]
        ModelType::XGBoost { .. } => "xgboost",
        #[cfg(feature = "svm")]
        ModelType::SVM { .. } => "svm",
    }
}
