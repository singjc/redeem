//! Model and training configuration.

use serde::{Deserialize, Serialize};

/// Architecture and input normalisation. Saved next to the weights; the ONNX export bakes the
/// normalisation in, so OpenDIA feeds raw values.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelConfig {
    /// Width of the per-fragment representation.
    pub d_model: usize,
    /// Hidden width of the attention block feed-forward layers.
    pub ff: usize,
    /// Attention blocks across fragments.
    pub blocks: usize,
    /// Channels of the fragment convolutions.
    pub conv_channels: usize,
    /// Convolution kernel width (odd).
    pub kernel: usize,
    /// Stride of the second fragment convolution (2 halves the RT bins before the projection).
    #[serde(default = "one_usize")]
    pub conv_stride: usize,
    /// Channels of the MS1 convolution.
    pub ms1_channels: usize,
    /// Width of the MS1 and scalar context representations.
    pub context: usize,
    /// Hidden width of the logit head.
    pub head: usize,
    /// Embedding width.
    pub embedding: usize,
    /// Scalar names, in input order.
    pub scalar_names: Vec<String>,
    /// Run descriptor names, in input order.
    pub run_names: Vec<String>,
    /// Per-scalar mean and inverse SD (inverse SD 0 drops a scalar, e.g. bit masks).
    pub scalar_mean: Vec<f32>,
    pub scalar_inv_std: Vec<f32>,
    /// Per-run-descriptor mean and inverse SD.
    pub run_mean: Vec<f32>,
    pub run_inv_std: Vec<f32>,
    /// Per-metadata-column mean and inverse SD (over occupied slots).
    pub fmeta_mean: Vec<f32>,
    pub fmeta_inv_std: Vec<f32>,
    /// 1 uses the MS1 input, 0 ignores it (set when the training dumps carry no MS1 signal).
    #[serde(default = "one")]
    pub ms1_scale: f32,
    /// Interpolate unsampled RT bins before the model (training and prediction).
    #[serde(default)]
    pub fill_gaps: bool,
}

fn one() -> f32 {
    1.0
}

fn one_usize() -> usize {
    1
}

impl ModelConfig {
    /// Default (small) architecture, identity normalisation. About 1 M multiply-adds per window,
    /// so OpenDIA can score every candidate window on the CPU.
    pub fn new(scalar_names: Vec<String>, run_names: Vec<String>) -> Self {
        let k = scalar_names.len();
        let r = run_names.len();
        Self {
            d_model: 64,
            ff: 128,
            blocks: 1,
            conv_channels: 16,
            kernel: 5,
            conv_stride: 2,
            ms1_channels: 8,
            context: 32,
            head: 32,
            embedding: 8,
            scalar_names,
            run_names,
            scalar_mean: vec![0.0; k],
            scalar_inv_std: vec![1.0; k],
            run_mean: vec![0.0; r],
            run_inv_std: vec![1.0; r],
            fmeta_mean: vec![0.0; crate::FMETA],
            fmeta_inv_std: vec![1.0; crate::FMETA],
            ms1_scale: 1.0,
            fill_gaps: false,
        }
    }

    /// Architecture by name: `small` (default), `tiny` (about 0.35 M multiply-adds per window) or
    /// `base` (about 13 M multiply-adds per window, 192 wide, 2 attention blocks).
    pub fn named(arch: &str, scalar_names: Vec<String>, run_names: Vec<String>) -> Option<Self> {
        let small = Self::new(scalar_names, run_names);
        match arch {
            "small" => Some(small),
            "tiny" => Some(Self {
                d_model: 32,
                ff: 64,
                conv_channels: 8,
                ms1_channels: 4,
                context: 16,
                head: 16,
                ..small
            }),
            "base" => Some(Self {
                d_model: 192,
                ff: 512,
                blocks: 2,
                conv_channels: 32,
                conv_stride: 1,
                ms1_channels: 16,
                context: 64,
                head: 64,
                embedding: 32,
                ..small
            }),
            _ => None,
        }
    }

    /// RT bins after the second fragment convolution.
    pub fn conv_bins(&self) -> usize {
        (crate::RT_BINS + 2 * (self.kernel / 2) - self.kernel) / self.conv_stride + 1
    }

    pub fn scalars(&self) -> usize {
        self.scalar_names.len()
    }

    pub fn runs(&self) -> usize {
        self.run_names.len()
    }

    /// Width of the fused window representation (pooled fragments, MS1, scalars).
    pub fn fused(&self) -> usize {
        self.d_model + 2 * self.context
    }
}

/// Training settings.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainConfig {
    pub epochs: usize,
    /// Windows per step (whole pair groups are added until the batch is full).
    pub batch: usize,
    pub learning_rate: f64,
    pub weight_decay: f64,
    /// Linear warm-up steps before the cosine decay.
    pub warmup_steps: usize,
    /// Share of training rows that get Poisson thinning (low-load augmentation).
    pub thinning_share: f64,
    /// Lowest kept intensity fraction of the thinning (log-uniform in [min, 1]).
    pub thinning_min: f64,
    /// Weight of the listwise term (pick the consensus window among its pair group's windows).
    pub listwise_weight: f64,
    /// Share of pair groups held out for early stopping.
    pub validation_share: f64,
    /// Stop after this many epochs without a better validation AUC.
    pub patience: usize,
    pub seed: u64,
    /// Architecture name for `ModelConfig::named`.
    #[serde(default = "small")]
    pub arch: String,
    /// Window scalars the model must not see (inverse SD set to 0).
    #[serde(default)]
    pub drop_scalars: Vec<String>,
    /// `window` (BCE per labelled window plus listwise per pair group) or `bag` (target versus
    /// decoy precursors, each scored by its best window, plus in-bag listwise).
    #[serde(default = "window")]
    pub objective: String,
    /// Labels TSV columns appended as model scalars (for example `network_score`).
    #[serde(default)]
    pub extra_scalars: Vec<String>,
    /// Interpolate unsampled RT bins.
    #[serde(default)]
    pub fill_gaps: bool,
}

fn window() -> String {
    "window".into()
}

fn small() -> String {
    "small".into()
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            epochs: 30,
            batch: 1024,
            learning_rate: 1e-3,
            weight_decay: 1e-2,
            warmup_steps: 500,
            thinning_share: 0.5,
            thinning_min: 0.05,
            listwise_weight: 0.5,
            validation_share: 0.05,
            patience: 4,
            seed: 1,
            arch: small(),
            drop_scalars: Vec::new(),
            objective: window(),
            extra_scalars: Vec::new(),
            fill_gaps: false,
        }
    }
}
