//! Spectrum-conditioned discrete diffusion for inverse peptide generation.
//!
//! The first implementation operates in residue/PTM token space and keeps the
//! existing chemistry-aware peptide graph encoder unchanged. The inverse model
//! consumes *observed* centroided MS/MS peaks, precursor m/z/charge, a noised
//! peptide-token sequence, and a diffusion timestep. It predicts the clean token
//! identity at every active sequence position.
//!
//! This is intentionally an x0-parameterized multinomial denoising scaffold.
//! Candidate initialization, exact reverse-posterior sampling, top-k generation,
//! cycle consistency, and forward-model rescoring are subsequent milestones.

use candle_core::{DType, Device, Module, Result, Tensor};
use candle_nn::{self as nn, loss, Embedding, Linear, VarBuilder};
use redeem_foundation::diffusion::*;
use redeem_foundation::featurize::Peptidoform;
use redeem_foundation::loss::contrastive_info_nce_loss;
use redeem_foundation::model::PrecursorContextBatch;
use redeem_foundation::rng::XorShift64Star;
use redeem_foundation::spectrum::FoundationSpectrumBatch;
use redeem_nn::layers::LayerNorm;

pub struct FoundationDiffusionBatch {
    /// Noised token ids `[batch, max_tokens]`.
    pub noisy_tokens: Tensor,
    /// CPU mirror of the exact noised token rows. This avoids device round-trips
    /// for chemistry featurization in whole-sequence refinement models.
    pub noisy_token_rows: Vec<Vec<u32>>,
    /// Active non-padding length (including EOS in the clean sequence contract)
    /// for each noised row.
    pub active_lengths: Vec<usize>,
    /// Clean token ids `[batch, max_tokens]`.
    pub clean_tokens: Tensor,
    /// Valid clean sequence mask including EOS `[batch, max_tokens]`.
    pub token_mask: Tensor,
    /// One-based integer diffusion timestep `[batch]`.
    pub timesteps: Tensor,
    /// Bounded continuous timestep features `[batch, 4]`.
    pub timestep_features: Tensor,
    /// Flattened valid positions used by cross-entropy.
    pub active_indices: Tensor,
    /// Clean classes aligned with `active_indices`.
    pub target_classes: Tensor,
    /// Zero-based active-token length classes `[batch]`, where class `k` means `k + 1` active tokens.
    pub length_targets: Tensor,
    /// Model-visible open-PTM sidecar `[batch, max_tokens, 2]`: normalized
    /// signed mass and a presence bit. Values are zero when the modification
    /// token itself is noised/masked, preventing target leakage.
    pub noisy_modification_features: Tensor,
    /// Clean normalized signed mass target `[batch, max_tokens]`.
    pub target_modification_mass_scaled: Tensor,
    /// 1 at clean generic modification positions, else 0.
    pub target_modification_mask: Tensor,
}

/// Deterministic multinomial forward-process collator.
#[derive(Debug, Clone)]
pub struct FoundationDiffusionCollator {
    config: FoundationDiffusionConfig,
    vocabulary: FoundationDiffusionVocabulary,
    open_ptm: bool,
}

impl FoundationDiffusionCollator {
    /// Construct the diffusion collator.
    pub fn new(config: FoundationDiffusionConfig) -> Result<Self> {
        config.validate().map_err(candle_core::Error::Msg)?;
        Ok(Self {
            config,
            vocabulary: FoundationDiffusionVocabulary,
            open_ptm: false,
        })
    }

    /// Construct the open-PTM collator used by v0.26.1.
    pub fn new_open_ptm(config: FoundationDiffusionConfig) -> Result<Self> {
        config.validate().map_err(candle_core::Error::Msg)?;
        Ok(Self {
            config,
            vocabulary: FoundationDiffusionVocabulary,
            open_ptm: true,
        })
    }

    /// Collate using deterministic random timesteps in `1..=diffusion_steps`.
    pub fn collate_random_timesteps(
        &self,
        peptides: &[Peptidoform],
        seed: u64,
        device: &Device,
    ) -> Result<FoundationDiffusionBatch> {
        let mut rng = XorShift64Star(seed ^ 0xa076_1d64_78bd_642f);
        let timesteps: Vec<usize> = peptides
            .iter()
            .map(|_| 1 + (rng.next_u64() as usize % self.config.diffusion_steps))
            .collect();
        self.collate(peptides, &timesteps, seed ^ 0x517c_c1b7_2722_0a95, device)
    }

    /// Collate with explicit timesteps, useful for deterministic tests/audits.
    pub fn collate(
        &self,
        peptides: &[Peptidoform],
        timesteps: &[usize],
        seed: u64,
        device: &Device,
    ) -> Result<FoundationDiffusionBatch> {
        self.collate_impl(peptides, timesteps, seed, false, device)
    }

    /// Collate a spectrum-forcing batch whose active peptide tokens are all replaced by MASK.
    ///
    /// The clean active-token mask is retained for this auxiliary training objective, so this is
    /// not yet a de-novo generation interface. It is intentionally useful for verifying that the
    /// spectrum/precursor path carries sequence information when x_t itself contains none.
    pub fn collate_all_masked(
        &self,
        peptides: &[Peptidoform],
        timestep: usize,
        device: &Device,
    ) -> Result<FoundationDiffusionBatch> {
        let timesteps = vec![timestep; peptides.len()];
        self.collate_impl(peptides, &timesteps, 0, true, device)
    }

    /// Build an inference batch from externally supplied noisy token rows.
    ///
    /// `active_lengths` define the non-padding prefix for each row. This is the
    /// generation-time counterpart of the training collator: no clean peptide is
    /// required, and the clean/target tensors are populated only as inert shape-
    /// compatible placeholders for the shared model input structure.
    pub fn collate_inference_tokens(
        &self,
        noisy_token_rows: &[Vec<u32>],
        active_lengths: &[usize],
        timestep: usize,
        device: &Device,
    ) -> Result<FoundationDiffusionBatch> {
        if noisy_token_rows.is_empty() || noisy_token_rows.len() != active_lengths.len() {
            candle_core::bail!(
                "diffusion inference collation requires non-empty token/length arrays of equal size"
            );
        }
        let alpha_bar = self
            .config
            .alpha_bar(timestep)
            .map_err(candle_core::Error::Msg)?;
        let batch = noisy_token_rows.len();
        let width = self.config.max_tokens;
        let mut noisy = Vec::<u32>::with_capacity(batch * width);
        let mut clean = vec![FOUNDATION_DIFFUSION_PAD; batch * width];
        let mut mask = vec![0.0f32; batch * width];
        let mut active_indices = Vec::<u32>::new();
        let mut target_classes = Vec::<u32>::new();
        let mut length_targets = Vec::<u32>::with_capacity(batch);
        let mut timesteps = Vec::<u32>::with_capacity(batch);
        let mut timestep_features = Vec::<f32>::with_capacity(batch * 4);

        for (batch_index, (row, &active_length)) in
            noisy_token_rows.iter().zip(active_lengths).enumerate()
        {
            if row.len() != width {
                candle_core::bail!(
                    "diffusion inference token row width {} does not match configured {width}",
                    row.len()
                );
            }
            if active_length == 0 || active_length > width {
                candle_core::bail!(
                    "diffusion inference active length {active_length} is outside 1..={width}"
                );
            }
            for (position, &token) in row.iter().enumerate() {
                if position < active_length {
                    if token == FOUNDATION_DIFFUSION_PAD {
                        candle_core::bail!(
                            "diffusion inference active token position {position} contains PAD"
                        );
                    }
                    mask[batch_index * width + position] = 1.0;
                    active_indices.push((batch_index * width + position) as u32);
                    target_classes.push(token);
                    clean[batch_index * width + position] = token;
                } else if token != FOUNDATION_DIFFUSION_PAD {
                    candle_core::bail!(
                        "diffusion inference padded token position {position} must contain PAD"
                    );
                }
            }
            noisy.extend_from_slice(row);
            length_targets.push((active_length - 1) as u32);
            timesteps.push(timestep as u32);
            timestep_features.extend_from_slice(&diffusion_timestep_features(
                timestep,
                self.config.diffusion_steps,
                alpha_bar,
            ));
        }

        let active_count = active_indices.len();
        let noisy_token_rows = noisy.chunks(width).map(|row| row.to_vec()).collect();
        Ok(FoundationDiffusionBatch {
            noisy_tokens: Tensor::from_vec(noisy, (batch, width), device)?.to_dtype(DType::U32)?,
            noisy_token_rows,
            active_lengths: active_lengths.to_vec(),
            clean_tokens: Tensor::from_vec(clean, (batch, width), device)?.to_dtype(DType::U32)?,
            token_mask: Tensor::from_vec(mask, (batch, width), device)?,
            timesteps: Tensor::from_vec(timesteps, batch, device)?.to_dtype(DType::U32)?,
            timestep_features: Tensor::from_vec(timestep_features, (batch, 4), device)?,
            active_indices: Tensor::from_vec(active_indices, active_count, device)?
                .to_dtype(DType::U32)?,
            target_classes: Tensor::from_vec(target_classes, active_count, device)?
                .to_dtype(DType::U32)?,
            length_targets: Tensor::from_vec(length_targets, batch, device)?
                .to_dtype(DType::U32)?,
            noisy_modification_features: Tensor::zeros((batch, width, 2), DType::F32, device)?,
            target_modification_mass_scaled: Tensor::zeros((batch, width), DType::F32, device)?,
            target_modification_mask: Tensor::zeros((batch, width), DType::F32, device)?,
        })
    }

    fn collate_impl(
        &self,
        peptides: &[Peptidoform],
        timesteps: &[usize],
        seed: u64,
        force_all_masked: bool,
        device: &Device,
    ) -> Result<FoundationDiffusionBatch> {
        if peptides.is_empty() || peptides.len() != timesteps.len() {
            candle_core::bail!(
                "diffusion collation requires non-empty peptide/timestep arrays of equal length"
            );
        }
        let b = peptides.len();
        let l = self.config.max_tokens;
        let mut clean = vec![FOUNDATION_DIFFUSION_PAD; b * l];
        let mut noisy = vec![FOUNDATION_DIFFUSION_PAD; b * l];
        let mut mask = vec![0.0f32; b * l];
        let mut active_indices = Vec::<u32>::new();
        let mut target_classes = Vec::<u32>::new();
        let mut length_targets = Vec::<u32>::with_capacity(b);
        let mut timestep_ids = Vec::<u32>::with_capacity(b);
        let mut timestep_features = Vec::<f32>::with_capacity(b * 4);
        let mut clean_mod_mass = vec![0.0f32; b * l];
        let mut clean_mod_mask = vec![0.0f32; b * l];
        let mut noisy_mod_features = vec![0.0f32; b * l * 2];
        let mut rng = XorShift64Star(seed ^ 0xa076_1d64_78bd_642f);

        for (batch_idx, (peptide, &timestep)) in peptides.iter().zip(timesteps).enumerate() {
            let (tokens, modification_mass_scaled, modification_mask) = if self.open_ptm {
                let row = self
                    .vocabulary
                    .encode_open_ptm(peptide, l, FOUNDATION_OPEN_PTM_MASS_SCALE_DA)
                    .map_err(candle_core::Error::Msg)?;
                (
                    row.tokens,
                    row.modification_mass_scaled,
                    row.modification_mask,
                )
            } else {
                (
                    self.vocabulary
                        .encode(peptide, l)
                        .map_err(candle_core::Error::Msg)?,
                    vec![0.0; l],
                    vec![0.0; l],
                )
            };
            let alpha_bar = self
                .config
                .alpha_bar(timestep)
                .map_err(candle_core::Error::Msg)?;
            timestep_ids.push(timestep as u32);
            timestep_features.extend_from_slice(&diffusion_timestep_features(
                timestep,
                self.config.diffusion_steps,
                alpha_bar,
            ));

            let mut active_length = 0usize;
            for (position, &token) in tokens.iter().enumerate() {
                let flat = batch_idx * l + position;
                clean[flat] = token;
                if token == FOUNDATION_DIFFUSION_PAD {
                    noisy[flat] = FOUNDATION_DIFFUSION_PAD;
                    continue;
                }
                active_length += 1;
                mask[flat] = 1.0;
                active_indices.push(flat as u32);
                target_classes.push(token);
                clean_mod_mass[flat] = modification_mass_scaled[position];
                clean_mod_mask[flat] = modification_mask[position];
                let noisy_token = if force_all_masked {
                    FOUNDATION_DIFFUSION_MASK
                } else if ((rng.next_u64() >> 11) as f64 / ((1u64 << 53) - 1) as f64) < alpha_bar {
                    token
                } else {
                    // Multinomial replacement over all non-padding categories,
                    // including MASK and EOS. Padding is structural and remains fixed.
                    {
                        let vocab_size = if self.open_ptm {
                            FOUNDATION_OPEN_PTM_VOCAB_SIZE
                        } else {
                            FOUNDATION_DIFFUSION_VOCAB_SIZE
                        };
                        1 + (rng.next_u64() % (vocab_size as u64 - 1)) as u32
                    }
                };
                noisy[flat] = noisy_token;
                // Expose modification mass only when the clean generic modification
                // token itself survives corruption. This prevents the sidecar from
                // leaking a masked/noised PTM target.
                if modification_mask[position] > 0.0 && noisy_token == token {
                    noisy_mod_features[flat * 2] = modification_mass_scaled[position];
                    noisy_mod_features[flat * 2 + 1] = 1.0;
                }
            }
            debug_assert!(active_length > 0 && active_length <= l);
            length_targets.push((active_length - 1) as u32);
        }

        let active_count = target_classes.len();
        debug_assert_eq!(active_indices.len(), active_count);

        let noisy_token_rows = noisy.chunks(l).map(|row| row.to_vec()).collect();
        let active_lengths = length_targets
            .iter()
            .map(|&value| value as usize + 1)
            .collect();
        Ok(FoundationDiffusionBatch {
            noisy_tokens: Tensor::from_vec(noisy, (b, l), device)?.to_dtype(DType::U32)?,
            noisy_token_rows,
            active_lengths,
            clean_tokens: Tensor::from_vec(clean, (b, l), device)?.to_dtype(DType::U32)?,
            token_mask: Tensor::from_vec(mask, (b, l), device)?,
            timesteps: Tensor::from_vec(timestep_ids, b, device)?.to_dtype(DType::U32)?,
            timestep_features: Tensor::from_vec(timestep_features, (b, 4), device)?,
            active_indices: Tensor::from_vec(active_indices, active_count, device)?
                .to_dtype(DType::U32)?,
            target_classes: Tensor::from_vec(target_classes, active_count, device)?
                .to_dtype(DType::U32)?,
            length_targets: Tensor::from_vec(length_targets, b, device)?.to_dtype(DType::U32)?,
            noisy_modification_features: Tensor::from_vec(noisy_mod_features, (b, l, 2), device)?,
            target_modification_mass_scaled: Tensor::from_vec(clean_mod_mass, (b, l), device)?,
            target_modification_mask: Tensor::from_vec(clean_mod_mask, (b, l), device)?,
        })
    }
}

/// Exact one-position reverse probabilities for the categorical forward process.
///
/// The forward process operates on the 27 non-padding states (`MASK`, `EOS`,
/// residues and PTM markers) with
/// `Q_t = (1 - beta_t) I + beta_t U`. The model predicts `p_theta(x0 | x_t)`.
/// This helper marginalizes the analytical posterior
/// `q(x_{t-1} | x_t, x0)` over that predicted clean-token distribution.
///
/// `x0_probabilities` must contain one value for every vocabulary id. PAD and
/// MASK are ignored as clean targets because neither occurs in a clean active
/// peptide sequence.
pub fn foundation_diffusion_reverse_probabilities(
    config: &FoundationDiffusionConfig,
    xt_token: u32,
    x0_probabilities: &[f64],
    timestep: usize,
) -> std::result::Result<Vec<f64>, String> {
    if x0_probabilities.len() != FOUNDATION_DIFFUSION_VOCAB_SIZE {
        return Err(format!(
            "reverse diffusion expected {} x0 probabilities, received {}",
            FOUNDATION_DIFFUSION_VOCAB_SIZE,
            x0_probabilities.len()
        ));
    }
    if xt_token == FOUNDATION_DIFFUSION_PAD || xt_token as usize >= FOUNDATION_DIFFUSION_VOCAB_SIZE
    {
        return Err(format!(
            "reverse diffusion x_t token {xt_token} is not a valid non-padding category"
        ));
    }

    let mut clean_probabilities = vec![0.0f64; FOUNDATION_DIFFUSION_VOCAB_SIZE];
    let mut clean_sum = 0.0f64;
    for token in FOUNDATION_DIFFUSION_EOS as usize..FOUNDATION_DIFFUSION_VOCAB_SIZE {
        let probability = x0_probabilities[token];
        if !(probability.is_finite() && probability >= 0.0) {
            return Err("reverse diffusion x0 probabilities must be finite/non-negative".into());
        }
        clean_probabilities[token] = probability;
        clean_sum += probability;
    }
    if !(clean_sum > 0.0 && clean_sum.is_finite()) {
        return Err("reverse diffusion x0 clean-target probability mass is zero".into());
    }
    for probability in &mut clean_probabilities {
        *probability /= clean_sum;
    }

    let beta_t = config.beta(timestep)?;
    let alpha_t = 1.0 - beta_t;
    let alpha_bar_t = config.alpha_bar(timestep)?;
    let alpha_bar_prev = if timestep == 1 {
        1.0
    } else {
        config.alpha_bar(timestep - 1)?
    };
    let categories = (FOUNDATION_DIFFUSION_VOCAB_SIZE - 1) as f64;
    let uniform = 1.0 / categories;
    let xt = xt_token as usize;

    let mut reverse = vec![0.0f64; FOUNDATION_DIFFUSION_VOCAB_SIZE];
    for previous in 1..FOUNDATION_DIFFUSION_VOCAB_SIZE {
        let step_probability = if previous == xt {
            alpha_t + beta_t * uniform
        } else {
            beta_t * uniform
        };
        let mut mixture = 0.0f64;
        for clean in FOUNDATION_DIFFUSION_EOS as usize..FOUNDATION_DIFFUSION_VOCAB_SIZE {
            let p_clean = clean_probabilities[clean];
            if p_clean == 0.0 {
                continue;
            }
            let previous_given_clean = if previous == clean {
                alpha_bar_prev + (1.0 - alpha_bar_prev) * uniform
            } else {
                (1.0 - alpha_bar_prev) * uniform
            };
            let xt_given_clean = if xt == clean {
                alpha_bar_t + (1.0 - alpha_bar_t) * uniform
            } else {
                (1.0 - alpha_bar_t) * uniform
            };
            mixture += p_clean * step_probability * previous_given_clean / xt_given_clean;
        }
        reverse[previous] = mixture;
    }

    let total: f64 = reverse.iter().sum();
    if !(total > 0.0 && total.is_finite()) {
        return Err("reverse diffusion posterior normalization is invalid".into());
    }
    for probability in &mut reverse {
        *probability /= total;
    }
    Ok(reverse)
}

fn diffusion_timestep_features(timestep: usize, total_steps: usize, alpha_bar: f64) -> [f32; 4] {
    let fraction = timestep as f64 / total_steps as f64;
    [
        fraction as f32,
        (std::f64::consts::PI * fraction).sin() as f32,
        (std::f64::consts::PI * fraction).cos() as f32,
        alpha_bar as f32,
    ]
}

/// Contextualized spectrum representation.
#[derive(Debug, Clone)]
pub struct FoundationDiffusionOutput {
    /// Clean-token logits `[batch, max_tokens, vocabulary]`.
    pub token_logits: Tensor,
    /// Bidirectional decoder hidden state before the clean-token head.
    pub decoder_hidden: Tensor,
    /// Cross-attention memory `[batch, 1 + peaks, model_dim]`, with the
    /// precursor summary prepended to the contextualized observed peaks.
    pub spectrum_memory: Tensor,
    /// Mask-aware pooled observed-spectrum embedding `[batch, model_dim]`.
    pub spectrum_embedding: Tensor,
    /// Active-token length logits `[batch, max_tokens]`; class `k` means `k + 1` active tokens.
    pub length_logits: Tensor,
    /// Predicted normalized signed mass at each token position when the open-PTM
    /// sidecar is enabled.
    pub modification_mass_prediction: Option<Tensor>,
}

/// Bidirectional foundation-model inverse scaffold.
#[derive(Clone)]
pub struct PeptideSpectrumDiffusionModel {
    config: FoundationDiffusionConfig,
    spectrum_encoder: FoundationSpectrumEncoder,
    token_embedding: Embedding,
    position_embedding: Embedding,
    precursor_projection: Linear,
    timestep_projection: Linear,
    modification_projection: Option<Linear>,
    layers: Vec<SpectrumConditionedDiffusionBlock>,
    output_norm: LayerNorm,
    token_head: Linear,
    length_head: Linear,
    modification_mass_head: Option<Linear>,
}

impl PeptideSpectrumDiffusionModel {
    /// Construct the legacy fixed-PTM observed-spectrum diffusion model.
    pub fn new(config: FoundationDiffusionConfig, vb: VarBuilder<'_>) -> Result<Self> {
        Self::new_with_open_ptm(config, vb, false)
    }

    /// Construct the v0.26.1 open-PTM model with generic site tokens and a
    /// continuous modification-mass sidecar/head.
    pub fn new_open_ptm(config: FoundationDiffusionConfig, vb: VarBuilder<'_>) -> Result<Self> {
        Self::new_with_open_ptm(config, vb, true)
    }

    fn new_with_open_ptm(
        config: FoundationDiffusionConfig,
        vb: VarBuilder<'_>,
        open_ptm: bool,
    ) -> Result<Self> {
        config.validate().map_err(candle_core::Error::Msg)?;
        let vocab_size = if open_ptm {
            FOUNDATION_OPEN_PTM_VOCAB_SIZE
        } else {
            FOUNDATION_DIFFUSION_VOCAB_SIZE
        };
        let spectrum_encoder = FoundationSpectrumEncoder::new(&config, vb.pp("spectrum_encoder"))?;
        let token_embedding = nn::embedding(
            vocab_size,
            config.model_dim,
            vb.pp("decoder.token_embedding"),
        )?;
        let position_embedding = nn::embedding(
            config.max_tokens,
            config.model_dim,
            vb.pp("decoder.position_embedding"),
        )?;
        let precursor_projection = nn::linear(6, config.model_dim, vb.pp("decoder.precursor"))?;
        let timestep_projection = nn::linear(4, config.model_dim, vb.pp("decoder.timestep"))?;
        let modification_projection = if open_ptm {
            Some(nn::linear(
                2,
                config.model_dim,
                vb.pp("decoder.open_ptm_input"),
            )?)
        } else {
            None
        };
        let mut layers = Vec::with_capacity(config.decoder_layers);
        for index in 0..config.decoder_layers {
            layers.push(SpectrumConditionedDiffusionBlock::new(
                &config,
                vb.pp(format!("decoder.layers.{index}")),
            )?);
        }
        let output_norm = LayerNorm::new(config.model_dim, 1e-5, vb.pp("decoder.output_norm"))?;
        let token_head = nn::linear(config.model_dim, vocab_size, vb.pp("decoder.token_head"))?;
        let length_head = nn::linear(
            config.model_dim,
            config.max_tokens,
            vb.pp("decoder.length_head"),
        )?;
        let modification_mass_head = if open_ptm {
            Some(nn::linear(
                config.model_dim,
                1,
                vb.pp("decoder.open_ptm_mass_head"),
            )?)
        } else {
            None
        };
        Ok(Self {
            config,
            spectrum_encoder,
            token_embedding,
            position_embedding,
            precursor_projection,
            timestep_projection,
            modification_projection,
            layers,
            output_norm,
            token_head,
            length_head,
            modification_mass_head,
        })
    }

    /// Predict the clean peptide/PTM token sequence from a noised sequence and observed spectrum.
    pub fn forward_t(
        &self,
        diffusion: &FoundationDiffusionBatch,
        spectrum: &FoundationSpectrumBatch,
        precursor: &PrecursorContextBatch,
        train: bool,
    ) -> Result<FoundationDiffusionOutput> {
        let (batch, token_len) = diffusion.noisy_tokens.dims2()?;
        let (spectrum_batch, _, _) = spectrum.peak_features.dims3()?;
        if batch != spectrum_batch {
            candle_core::bail!(
                "diffusion/spectrum batch mismatch: diffusion {batch}, spectrum {spectrum_batch}"
            );
        }
        if token_len != self.config.max_tokens {
            candle_core::bail!(
                "diffusion token width {token_len} does not match configured {}",
                self.config.max_tokens
            );
        }

        let spectrum_encoding = self.spectrum_encoder.forward_t(spectrum, train)?;
        let token_embedding = self.token_embedding.forward(&diffusion.noisy_tokens)?;
        let positions: Vec<u32> = (0..token_len as u32).collect();
        let position_ids = Tensor::from_vec(positions, token_len, diffusion.noisy_tokens.device())?
            .to_dtype(DType::U32)?;
        let position_embedding = self
            .position_embedding
            .forward(&position_ids)?
            .unsqueeze(0)?
            .broadcast_as((batch, token_len, self.config.model_dim))?;

        let scaled_precursor_mz = precursor
            .precursor_mz
            .affine(1.0 / 2_000.0, 0.0)?
            .unsqueeze(1)?;
        let scaled_charge = precursor.charge.affine(1.0 / 6.0, 0.0)?.unsqueeze(1)?;
        let charge_squared = precursor
            .charge
            .broadcast_mul(&precursor.charge)?
            .affine(1.0 / 36.0, 0.0)?
            .unsqueeze(1)?;
        let physical_present = precursor
            .precursor_mz_present
            .broadcast_mul(&precursor.charge_present)?;
        let neutral_mass_proxy = precursor
            .precursor_mz
            .broadcast_mul(&precursor.charge)?
            .broadcast_mul(&physical_present)?
            .affine(1.0 / 6_000.0, 0.0)?
            .unsqueeze(1)?;
        let precursor_mz_present = precursor.precursor_mz_present.unsqueeze(1)?;
        let charge_present = precursor.charge_present.unsqueeze(1)?;
        let precursor_features = Tensor::cat(
            &[
                &scaled_precursor_mz,
                &scaled_charge,
                &neutral_mass_proxy,
                &charge_squared,
                &precursor_mz_present,
                &charge_present,
            ],
            1,
        )?;
        let precursor_summary = self.precursor_projection.forward(&precursor_features)?;

        // Give cross-attention an explicit precursor token, matching the
        // information-flow pattern used by successful spectrum-to-peptide
        // encoder/decoder models. The shuffled-spectrum ablation keeps this
        // token matched, so any matched-vs-shuffled gain still isolates the
        // observed peak memory rather than precursor context.
        let precursor_memory = precursor_summary.unsqueeze(1)?;
        let spectrum_memory =
            Tensor::cat(&[&precursor_memory, &spectrum_encoding.peak_embeddings], 1)?;
        let precursor_memory_mask =
            Tensor::ones((batch, 1), DType::F32, diffusion.noisy_tokens.device())?;
        let spectrum_memory_mask = Tensor::cat(&[&precursor_memory_mask, &spectrum.peak_mask], 1)?;

        let length_hidden = (&spectrum_encoding.spectrum_embedding + &precursor_summary)?;
        let length_logits = self.length_head.forward(&length_hidden)?;
        let precursor_embedding = precursor_summary.unsqueeze(1)?.broadcast_as((
            batch,
            token_len,
            self.config.model_dim,
        ))?;
        let timestep_embedding = self
            .timestep_projection
            .forward(&diffusion.timestep_features)?
            .unsqueeze(1)?
            .broadcast_as((batch, token_len, self.config.model_dim))?;

        let mut hidden = (((token_embedding + position_embedding)? + precursor_embedding)?
            + timestep_embedding)?;
        if let Some(projection) = &self.modification_projection {
            let modification_embedding =
                projection.forward(&diffusion.noisy_modification_features)?;
            hidden = (hidden + modification_embedding)?;
        }
        let token_mask = diffusion.token_mask.unsqueeze(2)?.broadcast_as((
            batch,
            token_len,
            self.config.model_dim,
        ))?;
        hidden = hidden.broadcast_mul(&token_mask)?;
        for layer in &self.layers {
            hidden = layer.forward_t(
                &hidden,
                &diffusion.token_mask,
                &spectrum_memory,
                &spectrum_memory_mask,
                train,
            )?;
        }
        hidden = self
            .output_norm
            .forward(&hidden)?
            .broadcast_mul(&token_mask)?;
        let token_logits = self.token_head.forward(&hidden)?;
        let modification_mass_prediction = self
            .modification_mass_head
            .as_ref()
            .map(|head| head.forward(&hidden).and_then(|value| value.squeeze(2)))
            .transpose()?;
        Ok(FoundationDiffusionOutput {
            token_logits,
            decoder_hidden: hidden,
            spectrum_memory,
            spectrum_embedding: spectrum_encoding.spectrum_embedding,
            length_logits,
            modification_mass_prediction,
        })
    }

    /// Return the model configuration.
    pub fn config(&self) -> &FoundationDiffusionConfig {
        &self.config
    }
}

/// Cross-entropy x0 reconstruction objective over all non-padding clean tokens.
/// Masked MSE for open-PTM signed mass prediction in normalized mass units.
pub fn foundation_diffusion_open_ptm_mass_loss(
    output: &FoundationDiffusionOutput,
    batch: &FoundationDiffusionBatch,
) -> Result<Tensor> {
    let Some(prediction) = &output.modification_mass_prediction else {
        return Tensor::new(0.0f32, batch.target_modification_mask.device());
    };
    let squared = (prediction - &batch.target_modification_mass_scaled)?
        .sqr()?
        .broadcast_mul(&batch.target_modification_mask)?;
    let numerator = squared.sum_all()?;
    let denominator = batch
        .target_modification_mask
        .sum_all()?
        .clamp(1.0, f64::INFINITY)?;
    numerator.broadcast_div(&denominator)
}

/// Mean absolute open-PTM mass error in Daltons.
pub fn foundation_diffusion_open_ptm_mass_mae_da(
    output: &FoundationDiffusionOutput,
    batch: &FoundationDiffusionBatch,
    mass_scale_da: f64,
) -> Result<Option<f64>> {
    let Some(prediction) = &output.modification_mass_prediction else {
        return Ok(None);
    };
    let count = batch
        .target_modification_mask
        .sum_all()?
        .to_scalar::<f32>()? as f64;
    if count <= 0.0 {
        return Ok(None);
    }
    let absolute = (prediction - &batch.target_modification_mass_scaled)?
        .abs()?
        .broadcast_mul(&batch.target_modification_mask)?
        .sum_all()?
        .to_scalar::<f32>()? as f64;
    Ok(Some(absolute / count * mass_scale_da))
}

pub fn foundation_diffusion_x0_loss(
    output: &FoundationDiffusionOutput,
    batch: &FoundationDiffusionBatch,
) -> Result<Tensor> {
    let (b, l, classes) = output.token_logits.dims3()?;
    if classes != FOUNDATION_DIFFUSION_VOCAB_SIZE && classes != FOUNDATION_OPEN_PTM_VOCAB_SIZE {
        candle_core::bail!(
            "diffusion logits expose {classes} classes, expected legacy {} or open-PTM {}",
            FOUNDATION_DIFFUSION_VOCAB_SIZE,
            FOUNDATION_OPEN_PTM_VOCAB_SIZE
        );
    }
    let flat_logits = output.token_logits.reshape((b * l, classes))?;
    let selected_logits = flat_logits.index_select(&batch.active_indices, 0)?;
    loss::cross_entropy(&selected_logits, &batch.target_classes)
}

/// Cross-entropy sequence-length objective used to initialize true de-novo generation.
///
/// Class `k` corresponds to `k + 1` active residue/PTM/EOS tokens. The target is
/// derived from the clean sequence during training but the prediction itself depends
/// only on the observed spectrum and precursor context.
pub fn foundation_diffusion_length_loss(
    output: &FoundationDiffusionOutput,
    batch: &FoundationDiffusionBatch,
) -> Result<Tensor> {
    let (_, classes) = output.length_logits.dims2()?;
    if classes == 0 {
        candle_core::bail!("diffusion length head exposes zero classes");
    }
    loss::cross_entropy(&output.length_logits, &batch.length_targets)
}

/// Symmetric contrastive alignment between observed-spectrum and chemistry-aware
/// peptide embeddings.
///
/// This is the first explicit bridge by which the inverse spectrum lane can
/// regularize the existing foundation representation. It is intentionally an
/// optional objective rather than being baked into the denoising loss.
pub fn foundation_spectrum_peptide_alignment_loss(
    spectrum_embedding: &Tensor,
    peptide_embedding: &Tensor,
    temperature: f64,
) -> Result<Tensor> {
    contrastive_info_nce_loss(spectrum_embedding, peptide_embedding, temperature)
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_nn::{VarBuilder, VarMap};
    use redeem_core::mass::{
        peptidoform_neutral_mass, precursor_mass_consistent, precursor_mass_error_da,
        PROTON_MASS_DA, WATER_MASS_DA,
    };
    use redeem_foundation::chemistry::common_unimod_definition;
    use redeem_foundation::featurize::{Modification, ModificationSite};
    use redeem_foundation::spectrum::FoundationSpectrumConfig;
    use redeem_foundation::FoundationSpectrum;

    fn modified_peptide() -> Peptidoform {
        let oxidation = common_unimod_definition(35).unwrap();
        let acetyl = common_unimod_definition(1).unwrap();
        Peptidoform {
            sequence: "PEPMIDEK".into(),
            modifications: vec![
                Modification::unimod(ModificationSite::NTerm, 0, 1, acetyl.mass_delta),
                Modification::unimod(ModificationSite::Residue(3), 3, 35, oxidation.mass_delta),
            ],
        }
    }

    #[test]
    fn residue_ptm_vocabulary_round_trips_current_corpus_chemistry() {
        let vocabulary = FoundationDiffusionVocabulary;
        let peptide = modified_peptide();
        let tokens = vocabulary.encode(&peptide, 32).unwrap();
        assert_eq!(tokens[0], FOUNDATION_DIFFUSION_NTERM_ACETYL);
        assert!(tokens.contains(&FOUNDATION_DIFFUSION_OXIDATION));
        let decoded = vocabulary.decode(&tokens).unwrap();
        assert_eq!(decoded, peptide);
    }

    #[test]
    fn multinomial_corruption_is_deterministic_and_schedule_adds_noise() {
        let device = Device::Cpu;
        let config = FoundationDiffusionConfig {
            max_tokens: 24,
            ..FoundationDiffusionConfig::default()
        };
        assert!(config.alpha_bar(1).unwrap() > config.alpha_bar(20).unwrap());
        let collator = FoundationDiffusionCollator::new(config).unwrap();
        let peptide = Peptidoform::unmodified("PEPTIDEK");
        let early = collator
            .collate(&[peptide.clone()], &[1], 7, &device)
            .unwrap();
        let early_again = collator.collate(&[peptide], &[1], 7, &device).unwrap();
        assert_eq!(
            early.noisy_tokens.to_vec2::<u32>().unwrap(),
            early_again.noisy_tokens.to_vec2::<u32>().unwrap()
        );
    }

    #[test]
    fn inference_collator_accepts_predicted_length_without_clean_peptide() {
        let device = Device::Cpu;
        let config = FoundationDiffusionConfig {
            max_tokens: 8,
            ..FoundationDiffusionConfig::default()
        };
        let collator = FoundationDiffusionCollator::new(config.clone()).unwrap();
        let mut row = vec![FOUNDATION_DIFFUSION_PAD; config.max_tokens];
        row[0] = FOUNDATION_DIFFUSION_MASK;
        row[1] = FOUNDATION_DIFFUSION_MASK;
        row[2] = FOUNDATION_DIFFUSION_EOS;
        let batch = collator
            .collate_inference_tokens(&[row], &[3], config.diffusion_steps, &device)
            .unwrap();
        assert_eq!(batch.noisy_tokens.dims(), &[1, 8]);
        assert_eq!(
            batch.token_mask.to_vec2::<f32>().unwrap()[0],
            vec![1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        );
        assert_eq!(batch.length_targets.to_vec1::<u32>().unwrap(), vec![2]);
    }

    #[test]
    fn reverse_categorical_posterior_is_normalized_and_t1_returns_clean_distribution() {
        let config = FoundationDiffusionConfig::default();
        let mut x0 = vec![0.0f64; FOUNDATION_DIFFUSION_VOCAB_SIZE];
        x0[3] = 0.7;
        x0[11] = 0.3;

        let posterior =
            foundation_diffusion_reverse_probabilities(&config, FOUNDATION_DIFFUSION_MASK, &x0, 1)
                .unwrap();
        let total: f64 = posterior.iter().sum();
        assert!((total - 1.0).abs() < 1e-10);
        assert!((posterior[3] - 0.7).abs() < 1e-10);
        assert!((posterior[11] - 0.3).abs() < 1e-10);
        assert_eq!(posterior[FOUNDATION_DIFFUSION_MASK as usize], 0.0);

        let later = foundation_diffusion_reverse_probabilities(
            &config,
            FOUNDATION_DIFFUSION_MASK,
            &x0,
            config.diffusion_steps,
        )
        .unwrap();
        assert!((later.iter().sum::<f64>() - 1.0).abs() < 1e-10);
        assert!(later[FOUNDATION_DIFFUSION_MASK as usize] > 0.0);
    }

    #[test]
    fn clean_diffusion_token_masses_match_decoded_peptidoform_mass() {
        let peptide = modified_peptide();
        let vocabulary = FoundationDiffusionVocabulary;
        let tokens = vocabulary.encode(&peptide, 32).unwrap();
        let token_mass: f64 = tokens
            .iter()
            .copied()
            .take_while(|&token| token != FOUNDATION_DIFFUSION_PAD)
            .map(|token| foundation_diffusion_token_mass_da(token).unwrap())
            .sum();
        let peptide_mass = peptidoform_neutral_mass(&peptide).unwrap();
        assert!((token_mass + WATER_MASS_DA - peptide_mass).abs() < 1e-5);
        assert!(foundation_diffusion_residue_ptm_valid(
            FOUNDATION_DIFFUSION_OXIDATION,
            'M'
        ));
        assert!(!foundation_diffusion_residue_ptm_valid(
            FOUNDATION_DIFFUSION_OXIDATION,
            'A'
        ));
        assert_eq!(foundation_diffusion_token_residue(3), Some('A'));
        assert_eq!(foundation_diffusion_token_residue(22), Some('Y'));
    }

    #[test]
    fn precursor_mass_constraint_round_trips_theoretical_mz() {
        let peptide = modified_peptide();
        let charge = 2;
        let neutral = peptidoform_neutral_mass(&peptide).unwrap();
        let mz = (neutral + charge as f64 * PROTON_MASS_DA) / charge as f64;
        let error = precursor_mass_error_da(&peptide, mz, charge).unwrap();
        assert!(error.abs() < 1e-8);
        assert!(precursor_mass_consistent(&peptide, mz, charge, 0.01).unwrap());
    }

    #[test]
    fn spectrum_conditioned_diffusion_forward_and_loss_have_expected_shapes() {
        let device = Device::Cpu;
        let config = FoundationDiffusionConfig {
            max_tokens: 24,
            model_dim: 32,
            num_attention_heads: 4,
            feed_forward_dim: 64,
            spectrum_layers: 1,
            decoder_layers: 1,
            spectrum: FoundationSpectrumConfig {
                max_peaks: 8,
                ..FoundationSpectrumConfig::default()
            },
            ..FoundationDiffusionConfig::default()
        };
        let spectra = vec![
            FoundationSpectrum::from_pairs([(100.0, 10.0), (250.0, 30.0), (500.0, 20.0)]),
            FoundationSpectrum::from_pairs([(120.0, 15.0), (330.0, 25.0), (700.0, 5.0)]),
        ];
        let spectrum_collator =
            redeem_foundation::FoundationSpectrumCollator::new(config.spectrum.clone()).unwrap();
        let spectrum_batch = spectrum_collator.collate(&spectra, &device).unwrap();
        let peptides = vec![
            Peptidoform::unmodified("PEPTIDEK"),
            Peptidoform::unmodified("MELTQK"),
        ];
        let diffusion_batch = FoundationDiffusionCollator::new(config.clone())
            .unwrap()
            .collate(&peptides, &[4, 17], 19, &device)
            .unwrap();
        let precursor = PrecursorContextBatch {
            charge: Tensor::new(&[2.0f32, 3.0], &device).unwrap(),
            charge_present: Tensor::ones(2, DType::F32, &device).unwrap(),
            precursor_mz: Tensor::new(&[500.0f32, 600.0], &device).unwrap(),
            precursor_mz_present: Tensor::ones(2, DType::F32, &device).unwrap(),
            nce: Tensor::zeros(2, DType::F32, &device).unwrap(),
            nce_present: Tensor::zeros(2, DType::F32, &device).unwrap(),
            instrument_ids: Tensor::zeros(2, DType::U32, &device).unwrap(),
            instrument_present: Tensor::zeros(2, DType::F32, &device).unwrap(),
        };
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &device);
        let model = PeptideSpectrumDiffusionModel::new(config.clone(), vb).unwrap();
        let output = model
            .forward_t(&diffusion_batch, &spectrum_batch, &precursor, true)
            .unwrap();
        assert_eq!(
            output.token_logits.dims(),
            &[2, config.max_tokens, FOUNDATION_DIFFUSION_VOCAB_SIZE]
        );
        assert_eq!(
            output.spectrum_memory.dims(),
            &[2, config.spectrum.max_peaks + 1, config.model_dim]
        );
        assert_eq!(output.spectrum_embedding.dims(), &[2, config.model_dim]);
        let value = foundation_diffusion_x0_loss(&output, &diffusion_batch)
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(value.is_finite());
        assert!(value >= 0.0);
    }
}

#[cfg(test)]
mod open_ptm_tests {
    use super::*;
    use redeem_foundation::featurize::{Modification, ModificationSite};

    #[test]
    fn open_ptm_encoding_accepts_unimod_and_arbitrary_mass_shifts_without_new_classes() {
        let peptide = Peptidoform {
            sequence: "ASK".into(),
            modifications: vec![
                Modification::unimod(ModificationSite::Residue(1), 1, 21, 79.96633),
                Modification::mass_delta(2, 299.1667),
                Modification::mass_delta_at_site(ModificationSite::NTerm, 0, -17.0265),
            ],
        };
        let vocabulary = FoundationDiffusionVocabulary;
        let encoded = vocabulary
            .encode_open_ptm(&peptide, 32, FOUNDATION_OPEN_PTM_MASS_SCALE_DA)
            .unwrap();
        assert!(encoded
            .tokens
            .contains(&FOUNDATION_DIFFUSION_OPEN_NTERM_MOD));
        assert_eq!(
            encoded
                .tokens
                .iter()
                .filter(|&&t| t == FOUNDATION_DIFFUSION_OPEN_RESIDUE_MOD)
                .count(),
            2
        );
        let decoded = vocabulary
            .decode_open_ptm(
                &encoded.tokens,
                &encoded.modification_mass_scaled,
                FOUNDATION_OPEN_PTM_MASS_SCALE_DA,
            )
            .unwrap();
        assert_eq!(decoded.sequence, peptide.sequence);
        let masses: Vec<f32> = decoded.modifications.iter().map(|m| m.mass_delta).collect();
        assert!(masses.iter().any(|m| (*m - 79.96633).abs() < 1.0e-3));
        assert!(masses.iter().any(|m| (*m - 299.1667).abs() < 1.0e-3));
        assert!(masses.iter().any(|m| (*m + 17.0265).abs() < 1.0e-3));
    }
}
