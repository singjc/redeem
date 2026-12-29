use clap::ArgMatches;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::PathBuf;

use redeem_foundation::TrainingConfig;

#[derive(Debug, Deserialize, Serialize, Clone)]
pub struct PropertyTrainConfig {
    pub version: String,
    pub train_data: String,
    pub validation_data: Option<String>,
    pub output_file: String,
    pub normalization: Option<String>,
    pub model_arch: String,
    pub device: String,
    pub batch_size: usize,
    pub validation_batch_size: Option<usize>,
    pub learning_rate: f32,
    pub epochs: usize,
    pub early_stopping_patience: usize,
    pub checkpoint_file: Option<String>,
    pub instrument: String,
    pub nce: i32,
    /// Which head to use for new untrained models: "linear", "mlp", or "small".
    pub head_type: String,
    /// If true and head_type == "small", enable the learnable scalar multiplier.
    pub head_learnable_scaler: bool,
    // Optional list of variable name prefixes to train (head-only training). Example: ["rt_decoder.nn."]
    pub train_var_prefixes: Option<Vec<String>>,
    /// Fraction of total steps used for LR warmup (0.0–1.0). Defaults to 0.12 if omitted.
    pub warmup_fraction: Option<f32>,
    #[serde(default = "default_progress")]
    pub progress: bool,
    /// Optional full configuration for the joint foundation trainer. When omitted,
    /// the shared batch/LR/epoch fields above are applied to foundation defaults.
    pub foundation: Option<TrainingConfig>,
}

fn default_progress() -> bool {
    true
}

impl Default for PropertyTrainConfig {
    fn default() -> Self {
        PropertyTrainConfig {
            version: clap::crate_version!().to_string(),
            train_data: String::new(),
            validation_data: None,
            output_file: String::from("rt_cnn_tf.safetensors"),
            normalization: Some(String::from("min_max")),
            model_arch: String::from("rt_cnn_tf"),
            device: String::from("cpu"),
            batch_size: 64,
            validation_batch_size: None,
            learning_rate: 1e-3,
            epochs: 10,
            early_stopping_patience: 5,
            checkpoint_file: None,
            instrument: String::from("QE"),
            nce: 20,
            train_var_prefixes: None,
            head_type: String::from("mlp"),
            head_learnable_scaler: false,
            warmup_fraction: Some(0.12),
            progress: true,
            foundation: None,
        }
    }
}

impl PropertyTrainConfig {
    pub fn from_arguments(config_path: &PathBuf, matches: &ArgMatches) -> anyhow::Result<Self> {
        let config_json = fs::read_to_string(config_path)
            .map_err(|e| anyhow::anyhow!("Failed to read config file: {}", e))?;

        let partial: serde_json::Value = serde_json::from_str(&config_json)?;
        let mut config = PropertyTrainConfig::default();

        macro_rules! load_or_default {
            ($field:ident) => {
                if let Some(val) = partial.get(stringify!($field)) {
                    if let Ok(parsed) = serde_json::from_value(val.clone()) {
                        config.$field = parsed;
                    } else {
                        log::warn!(
                            "Config Invalid value for '{}', using default: {:?}",
                            stringify!($field),
                            config.$field
                        );
                    }
                } else {
                    log::warn!(
                        "Config Missing field '{}', using default: {:?}",
                        stringify!($field),
                        config.$field
                    );
                }
            };
        }

        load_or_default!(train_data);
        load_or_default!(validation_data);
        load_or_default!(output_file);
        load_or_default!(normalization);
        load_or_default!(model_arch);
        load_or_default!(device);
        load_or_default!(batch_size);
        load_or_default!(validation_batch_size);
        load_or_default!(learning_rate);
        load_or_default!(epochs);
        load_or_default!(early_stopping_patience);
        load_or_default!(checkpoint_file);
        load_or_default!(instrument);
        load_or_default!(nce);
        load_or_default!(head_type);
        load_or_default!(head_learnable_scaler);
        load_or_default!(train_var_prefixes);
        load_or_default!(warmup_fraction);
        load_or_default!(progress);

        // An explicit `foundation` block selects the joint foundation trainer's full
        // hyperparameter set. Silently replacing a malformed block with the default
        // trainer would run an experiment the user did not ask for, so fail closed.
        // An omitted (or `null`) block keeps the shared-field defaults.
        match partial.get("foundation") {
            Some(val) => {
                // serde's struct derive also accepts JSON arrays (positional fields), so
                // `[]` would otherwise parse as an all-default config. Require an object.
                if !(val.is_object() || val.is_null()) {
                    anyhow::bail!(
                        "Invalid 'foundation' training config in {}: expected a JSON object or null, found {}",
                        config_path.display(),
                        val
                    );
                }
                config.foundation = serde_json::from_value(val.clone()).map_err(|e| {
                    anyhow::anyhow!(
                        "Invalid 'foundation' training config in {}: {}",
                        config_path.display(),
                        e
                    )
                })?;
            }
            None => log::warn!(
                "Config Missing field 'foundation', using default: {:?}",
                config.foundation
            ),
        }

        // Apply CLI overrides
        if let Some(train_data) = matches.get_one::<String>("train_data") {
            config.train_data = train_data.clone();
        }
        if let Some(validation_data) = matches.get_one::<String>("validation_data") {
            config.validation_data = Some(validation_data.clone());
        }
        if let Some(output_file) = matches.get_one::<String>("output_file") {
            config.output_file = output_file.clone();
        }
        if let Some(model_arch) = matches.get_one::<String>("model_arch") {
            config.model_arch = model_arch.clone();
        }
        if let Some(checkpoint_file) = matches.get_one::<String>("checkpoint_file") {
            config.checkpoint_file = Some(checkpoint_file.clone());
        }

        Ok(config)
    }
}
