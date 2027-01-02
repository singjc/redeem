//! Configuration for the chemistry-aware peptide foundation encoder.

use serde::{Deserialize, Serialize};

use super::acquisition_context::InstrumentContextSpec;

/// Non-negative output activation used by the forward MS2 intensity head.
///
/// Historical checkpoints/configs default to [`Self::Relu`]. The v0.13.8
/// candidate uses a fixed high-beta Softplus so negative pre-activations retain
/// a learning signal without introducing a new hyperparameter sweep.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Ms2OutputActivation {
    /// Historical hard rectifier. Negative pre-activations have zero gradient.
    #[default]
    Relu,
    /// v0.13.8 smooth positive rescue: Softplus with fixed beta=5.
    #[serde(rename = "softplus-v0138")]
    Softplus,
}

impl Ms2OutputActivation {
    /// Stable CLI/config spelling.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Relu => "relu",
            Self::Softplus => "softplus-v0138",
        }
    }
}

impl std::str::FromStr for Ms2OutputActivation {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.trim().to_ascii_lowercase().as_str() {
            "relu" => Ok(Self::Relu),
            "softplus-v0138" | "softplus" => Ok(Self::Softplus),
            other => Err(format!(
                "unsupported foundation MS2 output activation {other:?}; expected relu or softplus-v0138"
            )),
        }
    }
}

/// Fixed Softplus beta used by the v0.13.8 controlled activation rescue.
pub const MS2_SOFTPLUS_BETA: f64 = 5.0;

/// Canonical compact-v3 fixture shape: sequence length, atoms per residue, atom features.
pub const V3_FIXTURE_SHAPE: [usize; 3] = [64, 24, 12];

/// Scalar context supplied to the CCS prediction head.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum CcsContextMode {
    /// Historical CCS context: scaled charge plus an explicit charge-presence mask.
    #[default]
    ChargePresence,
    /// Physics-conditioned CCS context: scaled neutral-mass proxy (`m/z * charge`) plus charge.
    ///
    /// This keeps the intrinsic peptide embedding acquisition-independent while giving the
    /// CCS head direct access to precursor size and charge without changing parameter shapes.
    NeutralMassCharge,
}

/// Frozen train-derived physical CCS prior used by the residual CCS head.
///
/// Coefficients operate on native CCS units using the feature order:
///
/// 0. intercept,
/// 1. charge / 4,
/// 2. charge^2 / 16,
/// 3. precursor m/z / 1000,
/// 4. (precursor m/z * charge) / 3000,
/// 5. peptide sequence length / 30,
/// 6. charge-present mask,
/// 7. precursor-m/z-present mask.
///
/// The native baseline is converted into the standardized CCS space used by
/// training before the learned CCS residual is added. Fitting these values on
/// a train-only partition keeps the shared peptide representation independent
/// of dataset-specific calibration.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CcsPhysicsBaselineConfig {
    /// Native-unit linear coefficients in the feature order documented above.
    pub coefficients_native: [f64; 8],
    /// Train-partition native CCS mean used by target standardization.
    pub target_mean_native: f64,
    /// Train-partition native CCS standard deviation used by target standardization.
    pub target_std_native: f64,
}

/// Hyperparameters for [`crate::PeptideFoundationEncoder`].
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct Config {
    /// Maximum peptide length accepted by the encoder.
    pub max_sequence_len: usize,
    /// Maximum number of heavy/pseudo atoms retained per residue graph.
    pub max_atoms_per_residue: usize,
    /// Width of the raw atom feature vector.
    pub atom_feature_dim: usize,
    /// Hidden width used by atom-level graph message passing.
    pub graph_hidden_dim: usize,
    /// Number of atom-level message-passing layers.
    pub graph_layers: usize,
    /// Shared residue/peptide embedding width.
    pub model_dim: usize,
    /// Number of self-attention heads in each peptide Transformer block.
    pub num_attention_heads: usize,
    /// Feed-forward width in each Transformer block.
    pub transformer_ff_dim: usize,
    /// Number of peptide Transformer blocks.
    pub transformer_layers: usize,
    /// Dropout probability used in Transformer blocks.
    pub dropout: f32,
    /// Dimension of the contrastive projection used for self-supervision.
    pub contrastive_dim: usize,
    /// Number of supported instrument-condition categories.
    pub instrument_vocab_size: usize,
    /// Number of MS2 fragment-intensity channels emitted per cleavage.
    pub ms2_fragment_channels: usize,
    /// Non-negative activation applied to raw MS2 head logits.
    pub ms2_output_activation: Ms2OutputActivation,
    /// Scalar precursor context supplied only to the CCS head.
    pub ccs_context_mode: CcsContextMode,
    /// Optional frozen train-derived physical CCS prior. When present, the
    /// trainable CCS head learns an additive residual in standardized target
    /// space rather than the entire CCS value from scratch.
    pub ccs_physics_baseline: Option<CcsPhysicsBaselineConfig>,
    /// Number of self-attention layers in the MS2 head. 0 (default) keeps the historical
    /// per-cleavage linear head that reads only the two flanking residue embeddings. A value
    /// > 0 inserts a small self-attention stack over the cleavage tokens, so each fragment
    /// prediction can see every other cleavage (fragmentation competition) without the
    /// teacher's O(L^2) pair grid.
    #[serde(default)]
    pub ms2_head_attention_layers: usize,
    /// Probability of dropping acquisition context (instrument + NCE, keeping charge) from
    /// the attention MS2 head per example during training. 0 (default) disables it. A value
    /// in (0,1) regularizes the head so it cannot overfit training-instrument signatures,
    /// which otherwise makes full-context predictions on unseen instruments worse than the
    /// context-free path. Only affects the attention MS2 head at train time.
    #[serde(default)]
    pub ms2_context_dropout: f64,
    /// Number of self-attention layers in the CCS head. 0 (default) pools the encoder's mean
    /// peptide embedding as before. A value > 0 runs a small self-attention stack over the
    /// residue embeddings (letting residues interact) before masked-mean pooling, giving the
    /// scalar CCS head some pairwise structure cheaply.
    #[serde(default)]
    pub ccs_head_attention_layers: usize,
    /// Make RT predictions independent of precursor context (charge, m/z, NCE, instrument).
    ///
    /// The pair encoder's CCS and MS2 task tokens carry precursor context. With this flag the
    /// RT token, global token and residue tokens may not attend to those two tokens, so the
    /// shared trunk stays context-free and context only fuses late, inside the CCS/MS2 tokens
    /// and heads. The RT specialist also receives an all-absent scalar context. The flag adds
    /// no parameters, so a historical checkpoint can be warm-started under it, but its RT head
    /// must be retrained before outputs are meaningful.
    ///
    /// Training YAML path: `model.peptide.charge_invariant_rt: true`. The field is omitted from
    /// serialized configs while it is `false`, so legacy checkpoint metadata stays byte-identical.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub charge_invariant_rt: bool,
    /// Make CCS (and RT) predictions independent of the acquisition context (NCE, instrument).
    ///
    /// In the pair encoder only the MS2 task token carries NCE and instrument. With this flag no
    /// other token (residues, RT, CCS, global) may attend to it, so the shared trunk and the CCS
    /// and RT paths never see the acquisition context. The MS2 token and the MS2 specialist,
    /// which embeds the instrument itself, still do. CCS still sees charge and m/z through its
    /// own task token. Calibrated CCS is a property of the ion, not the instrument; without the
    /// flag the CCS head can learn per-instrument offsets that turn into a bias whenever the
    /// caller's context differs (for example, no instrument given). No parameters are added.
    ///
    /// Training YAML path: `model.peptide.acquisition_invariant_ccs: true`. Omitted from
    /// serialized configs while `false`.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub acquisition_invariant_ccs: bool,
    /// Decoupled-geometry experiment: drop the acquisition context (charge, m/z, neutral-mass
    /// proxy) from the CCS task token so the shared pair trunk computes a context-free CCS
    /// geometry embedding, and re-inject charge only in the cheap CCS head. Unlike
    /// `acquisition_invariant_ccs` this adds NO attention mask (so it does not cut the CCS/MS2
    /// cross-task pathway the earlier invariance run accidentally severed); it only makes the CCS
    /// token itself context-free. If CCS holds, the CCS geometry is cacheable per peptide and a
    /// charge-conditioned head can run cheaply per charge (fast proteome-digest serving).
    ///
    /// Training YAML path: `model.peptide.context_free_ccs_trunk: true`. Omitted while `false`.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub context_free_ccs_trunk: bool,
    /// Factorized structured instrument context (see `foundation::acquisition_context`).
    ///
    /// When present, instrument id `i` names one (instrument level, activation, FAIMS) context and
    /// every instrument embedding is the sum of a per-context residual and per-component tables
    /// (model, series, vendor, analyzer, mobility, activation, FAIMS). Filled by training from the
    /// corpus `acquisition_context` vocabulary; omitted from serialized configs when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub instrument_context: Option<InstrumentContextSpec>,
    /// Pair-state channel width of the pair encoder (`None` = 128, the historical width).
    ///
    /// Pair-state work grows with length squared and dominates inference time, so compact
    /// deployment students shrink it. Training YAML path: `model.peptide.pair_dim`. Omitted from
    /// serialized configs while unset, so legacy checkpoint metadata stays byte-identical.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pair_dim: Option<usize>,
    /// Hidden width of each pair transition (`None` = 512). YAML: `model.peptide.pair_ff_dim`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pair_ff_dim: Option<usize>,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            max_sequence_len: 64,
            max_atoms_per_residue: 20,
            atom_feature_dim: 12,
            graph_hidden_dim: 64,
            graph_layers: 3,
            model_dim: 192,
            num_attention_heads: 4,
            transformer_ff_dim: 768,
            transformer_layers: 4,
            dropout: 0.05,
            contrastive_dim: 128,
            instrument_vocab_size: 16,
            ms2_fragment_channels: 8,
            ms2_output_activation: Ms2OutputActivation::Relu,
            ccs_context_mode: CcsContextMode::ChargePresence,
            ccs_physics_baseline: None,
            ms2_head_attention_layers: 0,
            ms2_context_dropout: 0.0,
            ccs_head_attention_layers: 0,
            charge_invariant_rt: false,
            acquisition_invariant_ccs: false,
            context_free_ccs_trunk: false,
            instrument_context: None,
            pair_dim: None,
            pair_ff_dim: None,
        }
    }
}

/// Historical pair-state width (checkpoints without `pair_dim`).
pub const DEFAULT_PAIR_DIM: usize = 128;
/// Historical pair-transition hidden width (checkpoints without `pair_ff_dim`).
pub const DEFAULT_PAIR_FF_DIM: usize = 512;

impl Config {
    /// Pair-state channel width.
    pub fn pair_dim(&self) -> usize {
        self.pair_dim.unwrap_or(DEFAULT_PAIR_DIM)
    }

    /// Pair-transition hidden width.
    pub fn pair_ff_dim(&self) -> usize {
        self.pair_ff_dim.unwrap_or(DEFAULT_PAIR_FF_DIM)
    }

    /// Whether two configs instantiate the same trainable parameter shapes/names.
    ///
    /// MS2 output activation and RT context isolation change forward/autograd semantics but
    /// do not add, remove, or resize parameters, so a historical ReLU checkpoint can be loaded into the
    /// v0.13.8 Softplus candidate for a controlled zero-step comparison.
    pub fn parameter_compatible_with(&self, other: &Self) -> bool {
        let mut left = self.clone();
        let mut right = other.clone();
        left.ms2_output_activation = Ms2OutputActivation::Relu;
        right.ms2_output_activation = Ms2OutputActivation::Relu;
        // Context isolation is an attention mask plus zeroed RT context: no parameters.
        left.charge_invariant_rt = false;
        right.charge_invariant_rt = false;
        left.acquisition_invariant_ccs = false;
        right.acquisition_invariant_ccs = false;
        // An explicit historical width is the same parameter shape as an unset one.
        for config in [&mut left, &mut right] {
            config.pair_dim = Some(config.pair_dim());
            config.pair_ff_dim = Some(config.pair_ff_dim());
        }
        left == right
    }

    /// Validate shape relationships that are required by the encoder.
    pub fn validate(&self) -> Result<(), String> {
        if self.max_sequence_len < 2 {
            return Err("max_sequence_len must be at least 2".into());
        }
        if self.max_atoms_per_residue < 4 {
            return Err("max_atoms_per_residue must be at least 4".into());
        }
        if self.atom_feature_dim != 12 {
            return Err(
                "the initial chemistry featurizer currently emits exactly 12 atom features".into(),
            );
        }
        if self.graph_layers == 0 || self.transformer_layers == 0 {
            return Err("graph_layers and transformer_layers must be non-zero".into());
        }
        if self.num_attention_heads == 0 || self.model_dim % self.num_attention_heads != 0 {
            return Err("model_dim must be divisible by num_attention_heads".into());
        }
        if !(0.0..1.0).contains(&self.dropout) {
            return Err("dropout must be in [0, 1)".into());
        }
        if !(0.0..1.0).contains(&self.ms2_context_dropout) {
            return Err("ms2_context_dropout must be in [0, 1)".into());
        }
        if self.pair_dim() == 0 || self.pair_ff_dim() == 0 {
            return Err("pair_dim and pair_ff_dim must be non-zero".into());
        }
        if let Some(spec) = &self.instrument_context {
            spec.validate(self.instrument_vocab_size)?;
        }
        if let Some(baseline) = &self.ccs_physics_baseline {
            if !baseline.target_mean_native.is_finite() {
                return Err("ccs_physics_baseline target_mean_native must be finite".into());
            }
            if !baseline.target_std_native.is_finite() || baseline.target_std_native <= 0.0 {
                return Err(
                    "ccs_physics_baseline target_std_native must be finite and positive".into(),
                );
            }
            if baseline
                .coefficients_native
                .iter()
                .any(|value| !value.is_finite())
            {
                return Err("ccs_physics_baseline coefficients_native must all be finite".into());
            }
        }
        Ok(())
    }
}

/// Shape-only view consumed by the graph featurizer.
impl From<Config> for redeem_foundation_featurizer::FoundationFeaturizerConfig {
    fn from(config: Config) -> Self {
        Self {
            max_sequence_len: config.max_sequence_len,
            max_atoms_per_residue: config.max_atoms_per_residue,
            atom_feature_dim: config.atom_feature_dim,
        }
    }
}
