//! Multi-task and contrastive losses for peptide foundation-model pretraining.
//!
//! A foundation batch can mix observations that have different subsets of RT,
//! CCS, and MS2 labels.  Dense target tensors are therefore paired with masks
//! and reduced only over observed values.  Self-supervision is provided by
//! masked-residue classification, masked chemistry reconstruction, and a
//! symmetric InfoNCE objective between independently corrupted peptide views.

use super::model::MultiTaskOutput;
use candle_core::{DType, Result, Tensor};
use candle_nn::loss;
use serde::{Deserialize, Serialize};

/// Optional labels supplied by heterogeneous proteomics training corpora.
///
/// Any unavailable task remains `None`; partially observed tasks use a dense
/// value tensor plus a binary mask of the same or broadcastable shape.
#[derive(Debug, Clone, Default)]
pub struct Targets {
    /// RT or normalized RT target `[batch, 1]`.
    pub rt: Option<Tensor>,
    /// Binary RT observation mask `[batch, 1]`.
    pub rt_mask: Option<Tensor>,
    /// CCS target `[batch, 1]`.
    pub ccs: Option<Tensor>,
    /// Binary CCS observation mask `[batch, 1]`.
    pub ccs_mask: Option<Tensor>,
    /// MS2 fragment-intensity target matching the model MS2 tensor.
    pub ms2: Option<Tensor>,
    /// Binary MS2 observation mask matching the model MS2 tensor.
    pub ms2_mask: Option<Tensor>,
    /// Flattened masked-residue class labels `[num_masked_positions]`.
    pub masked_residue_classes: Option<Tensor>,
    /// Flattened indices into `[batch * sequence]` selecting corrupted positions.
    pub masked_residue_indices: Option<Tensor>,
    /// Chemistry-reconstruction target `[batch, residues, atom_feature_dim]`.
    pub chemistry: Option<Tensor>,
    /// Binary chemistry mask `[batch, residues, 1]` or full target shape.
    pub chemistry_mask: Option<Tensor>,
}

/// Optional outputs from a frozen foundation-model teacher.
#[derive(Debug, Clone, Default)]
pub struct TeacherOutputs {
    /// Teacher RT/iRT prediction `[batch, 1]`.
    pub rt: Option<Tensor>,
    /// Teacher CCS prediction `[batch, 1]`.
    pub ccs: Option<Tensor>,
    /// Teacher fragment intensities matching the native MS2 output.
    pub ms2: Option<Tensor>,
    /// Teacher-forced inverse decoder logits `[batch, tokens, vocabulary]`.
    pub inverse_token_logits: Option<Tensor>,
}

/// Weights for combining frozen-teacher regression with native objectives.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct DistillationConfig {
    pub rt_weight: f64,
    pub ccs_weight: f64,
    pub ms2_weight: f64,
    pub inverse_token_weight: f64,
    /// Relational (RKD) match of the student's residue embeddings to the teacher's
    /// row-normalized self-similarity (Gram) matrix. Width-agnostic, so it works when the
    /// student is narrower than the teacher. Zero disables it (and the teacher embedding pass).
    pub embedding_weight: f64,
}

impl Default for DistillationConfig {
    fn default() -> Self {
        Self {
            rt_weight: 0.0,
            ccs_weight: 0.0,
            ms2_weight: 0.0,
            inverse_token_weight: 0.0,
            embedding_weight: 0.0,
        }
    }
}

impl DistillationConfig {
    pub fn validate(self) -> Result<Self> {
        for (name, value) in [
            ("RT", self.rt_weight),
            ("CCS", self.ccs_weight),
            ("MS2", self.ms2_weight),
            ("inverse token", self.inverse_token_weight),
            ("embedding", self.embedding_weight),
        ] {
            if !(value >= 0.0 && value.is_finite()) {
                candle_core::bail!(
                    "foundation distillation {name} weight must be finite and non-negative"
                );
            }
        }
        Ok(self)
    }
}

/// Native loss plus optional RT, CCS, and MS2 teacher matching terms.
#[derive(Debug, Clone)]
pub struct DistillationLosses {
    pub total: Tensor,
    pub native: Losses,
    pub teacher_rt: Option<Tensor>,
    pub teacher_ccs: Option<Tensor>,
    pub teacher_ms2: Option<Tensor>,
    pub teacher_inverse_tokens: Option<Tensor>,
}

/// Compose native supervised losses with available frozen-teacher predictions.
pub fn multi_task_loss_with_distillation(
    output: &MultiTaskOutput,
    targets: &Targets,
    teacher: &TeacherOutputs,
    weights: LossWeights,
    ms2_config: Ms2LossConfig,
    distillation: DistillationConfig,
) -> Result<DistillationLosses> {
    let distillation = distillation.validate()?;
    let native = multi_task_loss_with_ms2_config(output, targets, weights, ms2_config)?;
    // Only active terms reach the teacher shape check, so e.g. RT-only distillation works
    // when student and teacher emit different MS2 channel counts.
    let active_term = |weight: f64, prediction: &Tensor, teacher: Option<&Tensor>| {
        if weight > 0.0 {
            paired_teacher_mse(prediction, teacher)
        } else {
            Ok(None)
        }
    };
    let teacher_rt = active_term(distillation.rt_weight, &output.rt, teacher.rt.as_ref())?;
    let teacher_ccs = active_term(distillation.ccs_weight, &output.ccs, teacher.ccs.as_ref())?;
    let teacher_ms2 = active_term(distillation.ms2_weight, &output.ms2, teacher.ms2.as_ref())?;
    let teacher_inverse_tokens = None;
    let mut total = native.total.clone();
    for (term, weight) in [
        (&teacher_rt, distillation.rt_weight),
        (&teacher_ccs, distillation.ccs_weight),
        (&teacher_ms2, distillation.ms2_weight),
    ] {
        if let Some(term) = term {
            total = (total + term.affine(weight, 0.0)?)?;
        }
    }
    Ok(DistillationLosses {
        total,
        native,
        teacher_rt,
        teacher_ccs,
        teacher_ms2,
        teacher_inverse_tokens,
    })
}

/// Match teacher-forced inverse decoder logits `[batch, max_tokens, vocabulary]`.
///
/// The squared error is averaged only over the active prediction positions
/// (`active_indices` into the flattened `batch * max_tokens` axis, as produced by the
/// causal collator) and the vocabulary axis, so padding never contributes.
pub fn inverse_token_distillation_loss(
    prediction: &Tensor,
    teacher: Option<&Tensor>,
    active_indices: &Tensor,
) -> Result<Option<Tensor>> {
    let Some(teacher) = teacher else {
        return Ok(None);
    };
    if prediction.dims() != teacher.dims() {
        candle_core::bail!(
            "inverse distillation requires matching teacher/student logits (same inverse.max_tokens and vocabulary): prediction {:?}, teacher {:?}",
            prediction.dims(),
            teacher.dims()
        );
    }
    let (batch, tokens, classes) = prediction.dims3()?;
    let active = |logits: &Tensor| -> Result<Tensor> {
        logits
            .reshape((batch * tokens, classes))?
            .index_select(active_indices, 0)
    };
    paired_teacher_mse(&active(prediction)?, Some(&active(teacher)?))
}

fn paired_teacher_mse(prediction: &Tensor, teacher: Option<&Tensor>) -> Result<Option<Tensor>> {
    let Some(teacher) = teacher else {
        return Ok(None);
    };
    if prediction.dims() != teacher.dims() {
        candle_core::bail!(
            "teacher loss shape mismatch: prediction {:?}, teacher {:?}",
            prediction.dims(),
            teacher.dims()
        );
    }
    Ok(Some((prediction - teacher)?.sqr()?.mean_all()?))
}

fn legacy_ms2_pearson_weight() -> f64 {
    0.0
}

/// Shape-aware MS2 objective configuration.
///
/// The historical behavior is represented by the default (`pointwise_weight=1`,
/// `cosine_weight=0`, raw intensities). This keeps existing checkpoints/configs
/// backward compatible while allowing controlled v0.13.7 continuation runs to
/// add a per-spectrum cosine term without changing the prediction head.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Ms2LossConfig {
    /// Weight multiplying the masked pointwise error.
    pub pointwise_weight: f64,
    /// Weight multiplying mean per-spectrum `(1 - cosine_similarity)`.
    pub cosine_weight: f64,
    /// Weight multiplying mean per-spectrum `(1 - Pearson correlation)`.
    /// Historical serialized configs default this to zero.
    #[serde(default = "legacy_ms2_pearson_weight")]
    pub pearson_weight: f64,
    /// Numerical stabilizer for cosine/correlation norms.
    pub cosine_epsilon: f64,
}

impl Default for Ms2LossConfig {
    fn default() -> Self {
        Self {
            pointwise_weight: 1.0,
            cosine_weight: 0.0,
            pearson_weight: 0.0,
            cosine_epsilon: 1.0e-8,
        }
    }
}

impl Ms2LossConfig {
    /// Controlled v0.13.7 first hypothesis: preserve raw calibrated MSE and add
    /// a shape term whose initial contribution is of comparable order.
    pub fn spectral_shape() -> Self {
        Self {
            pointwise_weight: 1.0,
            cosine_weight: 0.25,
            pearson_weight: 0.25,
            cosine_epsilon: 1.0e-8,
        }
    }

    /// Validate finite/non-negative weights and a positive numerical stabilizer.
    pub fn validate(self) -> Result<Self> {
        for (name, value) in [
            ("MS2 pointwise weight", self.pointwise_weight),
            ("MS2 cosine weight", self.cosine_weight),
            ("MS2 Pearson weight", self.pearson_weight),
        ] {
            if !(value >= 0.0 && value.is_finite()) {
                candle_core::bail!("foundation {name} must be finite and non-negative");
            }
        }
        if self.pointwise_weight == 0.0 && self.cosine_weight == 0.0 && self.pearson_weight == 0.0 {
            candle_core::bail!(
                "foundation MS2 objective requires at least one positive component weight"
            );
        }
        if !(self.cosine_epsilon > 0.0 && self.cosine_epsilon.is_finite()) {
            candle_core::bail!("foundation MS2 cosine epsilon must be finite and positive");
        }
        Ok(self)
    }
}

/// Unweighted component losses for one MS2 prediction tensor.
#[derive(Debug, Clone)]
pub struct Ms2Losses {
    /// Configured weighted sum of pointwise and shape terms.
    pub total: Tensor,
    /// Historical raw max-normalized masked intensity MSE.
    pub pointwise: Tensor,
    /// Mean per-spectrum `(1 - cosine_similarity)` over annotated channels.
    pub cosine: Tensor,
    /// Mean per-spectrum `(1 - Pearson correlation)` over annotated channels.
    pub pearson: Tensor,
}

/// Relative contributions of supervised and self-supervised objectives.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(default)]
pub struct LossWeights {
    /// Weight for RT/iRT regression.
    pub rt: f64,
    /// Weight for CCS regression.
    pub ccs: f64,
    /// Weight for MS2 intensity regression.
    pub ms2: f64,
    /// Weight for masked-residue reconstruction.
    pub masked_residue: f64,
    /// Weight for residue chemistry reconstruction.
    pub chemistry: f64,
    /// Weight for contrastive view alignment.
    pub contrastive: f64,
}

impl Default for LossWeights {
    fn default() -> Self {
        Self {
            rt: 1.0,
            ccs: 1.0,
            ms2: 1.0,
            masked_residue: 0.25,
            chemistry: 0.25,
            contrastive: 0.10,
        }
    }
}

/// Individual loss terms and their weighted supervised/self-supervised total.
#[derive(Debug, Clone)]
pub struct Losses {
    /// Weighted sum excluding the optional contrastive term, which requires a
    /// second model view and is composed by the trainer.
    pub total: Tensor,
    /// RT loss when RT labels were supplied.
    pub rt: Option<Tensor>,
    /// CCS loss when CCS labels were supplied.
    pub ccs: Option<Tensor>,
    /// Configured composite MS2 loss when fragment labels were supplied.
    pub ms2: Option<Tensor>,
    /// Pointwise component of the MS2 loss before its component weight.
    pub ms2_pointwise: Option<Tensor>,
    /// Per-spectrum cosine-shape component of the MS2 loss before its component weight.
    pub ms2_cosine: Option<Tensor>,
    /// Masked-residue loss when corruption labels were supplied.
    pub masked_residue: Option<Tensor>,
    /// Chemistry reconstruction loss when targets were supplied.
    pub chemistry: Option<Tensor>,
}

/// Compose all single-view losses while tolerating partially missing labels.
pub fn multi_task_loss(
    output: &MultiTaskOutput,
    targets: &Targets,
    weights: LossWeights,
) -> Result<Losses> {
    multi_task_loss_with_ms2_config(output, targets, weights, Ms2LossConfig::default())
}

/// Compose single-view losses with an explicit shape-aware MS2 objective.
pub fn multi_task_loss_with_ms2_config(
    output: &MultiTaskOutput,
    targets: &Targets,
    weights: LossWeights,
    ms2_config: Ms2LossConfig,
) -> Result<Losses> {
    let ms2_config = ms2_config.validate()?;
    let rt = paired_masked_mse(&output.rt, targets.rt.as_ref(), targets.rt_mask.as_ref())?;
    let ccs = paired_masked_mse(&output.ccs, targets.ccs.as_ref(), targets.ccs_mask.as_ref())?;
    let ms2_components = paired_ms2_loss(
        &output.ms2,
        targets.ms2.as_ref(),
        targets.ms2_mask.as_ref(),
        ms2_config,
    )?;
    let ms2 = ms2_components.as_ref().map(|losses| losses.total.clone());
    let chemistry = paired_masked_mse(
        &output.chemistry_reconstruction,
        targets.chemistry.as_ref(),
        targets.chemistry_mask.as_ref(),
    )?;
    let masked_residue = match (
        targets.masked_residue_indices.as_ref(),
        targets.masked_residue_classes.as_ref(),
    ) {
        (Some(indices), Some(classes)) => {
            let (batch, sequence, classes_count) = output.residue_logits.dims3()?;
            let flat_logits = output
                .residue_logits
                .reshape((batch * sequence, classes_count))?;
            let selected_logits = flat_logits.index_select(indices, 0)?;
            Some(loss::cross_entropy(&selected_logits, classes)?)
        }
        (None, None) => None,
        _ => candle_core::bail!(
            "masked_residue_indices and masked_residue_classes must either both be present or both be absent"
        ),
    };

    let mut weighted = Vec::new();
    if let Some(value) = &rt {
        weighted.push(value.affine(weights.rt, 0.0)?);
    }
    if let Some(value) = &ccs {
        weighted.push(value.affine(weights.ccs, 0.0)?);
    }
    if let Some(value) = &ms2 {
        weighted.push(value.affine(weights.ms2, 0.0)?);
    }
    if let Some(value) = &masked_residue {
        weighted.push(value.affine(weights.masked_residue, 0.0)?);
    }
    if let Some(value) = &chemistry {
        weighted.push(value.affine(weights.chemistry, 0.0)?);
    }
    if weighted.is_empty() {
        candle_core::bail!("multi_task_loss requires at least one available target");
    }
    let mut total = weighted[0].clone();
    for term in weighted.iter().skip(1) {
        total = (total + term)?;
    }

    Ok(Losses {
        total,
        rt,
        ccs,
        ms2,
        ms2_pointwise: ms2_components
            .as_ref()
            .map(|losses| losses.pointwise.clone()),
        ms2_cosine: ms2_components.as_ref().map(|losses| losses.cosine.clone()),
        masked_residue,
        chemistry,
    })
}

/// Symmetric InfoNCE loss between two independently corrupted peptide views.
///
/// Each row is treated as the positive pair for the corresponding row in the
/// other view; other samples in the batch provide in-batch negatives.  Batch
/// size should therefore be greater than one for a useful training signal.
pub fn contrastive_info_nce_loss(
    first_projection: &Tensor,
    second_projection: &Tensor,
    temperature: f64,
) -> Result<Tensor> {
    if !(temperature > 0.0 && temperature.is_finite()) {
        candle_core::bail!("contrastive temperature must be positive and finite");
    }
    let (batch, dim) = first_projection.dims2()?;
    let (second_batch, second_dim) = second_projection.dims2()?;
    if batch != second_batch || dim != second_dim {
        candle_core::bail!(
            "contrastive projection mismatch: first [{batch}, {dim}], second [{second_batch}, {second_dim}]"
        );
    }
    if batch == 0 {
        candle_core::bail!("contrastive loss requires a non-empty batch");
    }

    let first = l2_normalize(first_projection)?;
    let second = l2_normalize(second_projection)?;
    let second_t = second.transpose(0, 1)?.contiguous()?;
    let first_t = first.transpose(0, 1)?.contiguous()?;
    let logits_ab = first.matmul(&second_t)?.affine(1.0 / temperature, 0.0)?;
    let logits_ba = second.matmul(&first_t)?.affine(1.0 / temperature, 0.0)?;
    let labels =
        Tensor::arange(0u32, batch as u32, first_projection.device())?.to_dtype(DType::U32)?;
    let loss_ab = loss::cross_entropy(&logits_ab, &labels)?;
    let loss_ba = loss::cross_entropy(&logits_ba, &labels)?;
    (loss_ab + loss_ba)?.affine(0.5, 0.0)
}

/// Compute the configured MS2 objective for one dense prediction/target/mask tensor.
pub fn ms2_loss(
    prediction: &Tensor,
    target: &Tensor,
    mask: &Tensor,
    config: Ms2LossConfig,
) -> Result<Ms2Losses> {
    let config = config.validate()?;
    if prediction.dims() != target.dims() {
        candle_core::bail!(
            "MS2 loss shape mismatch: prediction {:?}, target {:?}",
            prediction.dims(),
            target.dims()
        );
    }
    let pointwise = masked_mse(prediction, target, mask)?;
    if config.cosine_weight == 0.0 && config.pearson_weight == 0.0 {
        let zero = pointwise.affine(0.0, 0.0)?;
        return Ok(Ms2Losses {
            total: pointwise.affine(config.pointwise_weight, 0.0)?,
            cosine: zero.clone(),
            pearson: zero,
            pointwise,
        });
    }

    let (batch, cleavage, channels) = prediction.dims3()?;
    let mask = mask.broadcast_as(prediction.dims())?;
    let flat_prediction = prediction.reshape((batch, cleavage * channels))?;
    let flat_target = target.reshape((batch, cleavage * channels))?;
    let flat_mask = mask.reshape((batch, cleavage * channels))?;
    let masked_prediction = flat_prediction.broadcast_mul(&flat_mask)?;
    let masked_target = flat_target.broadcast_mul(&flat_mask)?;
    let dot = masked_prediction.broadcast_mul(&masked_target)?.sum(1)?;
    let prediction_norm = (masked_prediction.sqr()?.sum(1)? + config.cosine_epsilon)?.sqrt()?;
    let target_norm = (masked_target.sqr()?.sum(1)? + config.cosine_epsilon)?.sqrt()?;
    let cosine = dot.broadcast_div(&prediction_norm.broadcast_mul(&target_norm)?)?;
    let shape = cosine.affine(-1.0, 1.0)?;

    // A spectrum contributes exactly once when it has at least one annotated channel.
    // Since the mask is binary, clamping the annotated count to [0, 1] is a cheap
    // differentiability-independent presence indicator.
    let spectrum_present = flat_mask.sum(1)?.clamp(0.0, 1.0)?;
    let cosine_numerator = shape.broadcast_mul(&spectrum_present)?.sum_all()?;
    let cosine_denominator = spectrum_present.sum_all()?.clamp(1.0, f64::INFINITY)?;
    let cosine_loss = cosine_numerator.broadcast_div(&cosine_denominator)?;

    let annotated_count = flat_mask.sum(1)?.clamp(1.0, f64::INFINITY)?;
    let pred_mean = masked_prediction.sum(1)?.broadcast_div(&annotated_count)?;
    let target_mean = masked_target.sum(1)?.broadcast_div(&annotated_count)?;
    let pred_centered = flat_prediction
        .broadcast_sub(&pred_mean.unsqueeze(1)?)?
        .broadcast_mul(&flat_mask)?;
    let target_centered = flat_target
        .broadcast_sub(&target_mean.unsqueeze(1)?)?
        .broadcast_mul(&flat_mask)?;
    let covariance = pred_centered.broadcast_mul(&target_centered)?.sum(1)?;
    let pred_variance = pred_centered.sqr()?.sum(1)?;
    let target_variance = target_centered.sqr()?.sum(1)?;
    let pearson_denominator =
        (pred_variance.broadcast_mul(&target_variance)? + config.cosine_epsilon)?.sqrt()?;
    let pearson = covariance.broadcast_div(&pearson_denominator)?;
    let pearson_shape = pearson.affine(-1.0, 1.0)?;
    let pearson_numerator = pearson_shape.broadcast_mul(&spectrum_present)?.sum_all()?;
    let pearson_loss = pearson_numerator.broadcast_div(&cosine_denominator)?;

    let total = ((pointwise.affine(config.pointwise_weight, 0.0)?
        + cosine_loss.affine(config.cosine_weight, 0.0)?)?
        + pearson_loss.affine(config.pearson_weight, 0.0)?)?;
    Ok(Ms2Losses {
        total,
        pointwise,
        cosine: cosine_loss,
        pearson: pearson_loss,
    })
}

fn paired_ms2_loss(
    prediction: &Tensor,
    target: Option<&Tensor>,
    mask: Option<&Tensor>,
    config: Ms2LossConfig,
) -> Result<Option<Ms2Losses>> {
    match (target, mask) {
        (Some(target), Some(mask)) => Ok(Some(ms2_loss(prediction, target, mask, config)?)),
        (None, None) => Ok(None),
        _ => candle_core::bail!(
            "foundation MS2 target and observation mask must be supplied together"
        ),
    }
}

fn paired_masked_mse(
    prediction: &Tensor,
    target: Option<&Tensor>,
    mask: Option<&Tensor>,
) -> Result<Option<Tensor>> {
    match (target, mask) {
        (Some(target), Some(mask)) => Ok(Some(masked_mse(prediction, target, mask)?)),
        (None, None) => Ok(None),
        _ => candle_core::bail!("foundation target and observation mask must be supplied together"),
    }
}

fn masked_mse(prediction: &Tensor, target: &Tensor, mask: &Tensor) -> Result<Tensor> {
    if prediction.dims() != target.dims() {
        candle_core::bail!(
            "masked MSE shape mismatch: prediction {:?}, target {:?}",
            prediction.dims(),
            target.dims()
        );
    }
    let mask = mask.broadcast_as(prediction.dims())?;
    let squared = (prediction - target)?.sqr()?.broadcast_mul(&mask)?;
    let numerator = squared.sum_all()?;
    let denominator = mask.sum_all()?.clamp(1.0, f64::INFINITY)?;
    numerator.broadcast_div(&denominator)
}

fn l2_normalize(values: &Tensor) -> Result<Tensor> {
    let denominator = values
        .sqr()?
        .sum(1)?
        .sqrt()?
        .clamp(1e-12, f64::INFINITY)?
        .unsqueeze(1)?;
    values.broadcast_div(&denominator)
}

/// Relational knowledge-distillation loss on residue embeddings.
///
/// Matches the student's row-normalized residue self-similarity (Gram) matrix to the teacher's.
/// Because the comparison is in the `[L, L]` similarity space, it is independent of the embedding
/// width, so a narrow student (e.g. model_dim 160) can be matched to the 320-wide teacher with no
/// projection parameters. Padded residues are masked out on both axes.
pub fn residue_relational_distillation_loss(
    student: &Tensor,
    teacher: &Tensor,
    residue_mask: &Tensor,
) -> Result<Tensor> {
    // student/teacher: [B, L, D_s] / [B, L, D_t]; residue_mask: [B, L].
    let (batch, length, _) = student.dims3()?;
    let (teacher_batch, teacher_length, _) = teacher.dims3()?;
    let (mask_batch, mask_length) = residue_mask.dims2()?;
    if (batch, length) != (teacher_batch, teacher_length)
        || (batch, length) != (mask_batch, mask_length)
    {
        candle_core::bail!(
            "relational distillation shape mismatch: student [{batch}, {length}, _], teacher [{teacher_batch}, {teacher_length}, _], mask [{mask_batch}, {mask_length}]"
        );
    }
    // eps inside the sqrt keeps the gradient finite for all-zero (e.g. padded) rows.
    let normalize = |e: &Tensor| -> Result<Tensor> {
        let norm = (e.sqr()?.sum_keepdim(2)? + 1e-12)?.sqrt()?; // [B, L, 1]
        e.broadcast_div(&norm)
    };
    let sn = normalize(student)?;
    let tn = normalize(&teacher.detach())?;
    let gs = sn.matmul(&sn.transpose(1, 2)?.contiguous()?)?; // [B, L, L]
    let gt = tn.matmul(&tn.transpose(1, 2)?.contiguous()?)?;
    let diff = (gs - gt)?.sqr()?; // [B, L, L]
                                  // Pairwise mask m_i * m_j over valid residues.
    let m = residue_mask.to_dtype(diff.dtype())?; // [B, L]
    let pair_mask = m.unsqueeze(2)?.broadcast_mul(&m.unsqueeze(1)?)?; // [B, L, L]
    let masked = (diff * &pair_mask)?;
    // Tensor-side denominator: no host sync, and an all-padding batch yields 0, not NaN.
    let denom = pair_mask.sum_all()?.clamp(1.0, f64::INFINITY)?;
    masked.sum_all()?.div(&denom)
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    #[test]
    fn contrastive_loss_is_finite_for_matching_views() {
        let device = Device::Cpu;
        let first = Tensor::new(&[[1.0f32, 0.0], [0.0, 1.0]], &device).unwrap();
        let second = Tensor::new(&[[0.9f32, 0.1], [0.1, 0.9]], &device).unwrap();
        let value = contrastive_info_nce_loss(&first, &second, 0.1)
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(value.is_finite());
        assert!(value >= 0.0);
    }

    #[test]
    fn ms2_cosine_term_is_per_spectrum_and_mask_aware() {
        let device = Device::Cpu;
        let prediction = Tensor::new(
            &[[[1.0f32, 0.0], [0.0, 0.0]], [[0.0f32, 1.0], [9.0, 9.0]]],
            &device,
        )
        .unwrap();
        let target = Tensor::new(
            &[[[1.0f32, 0.0], [1.0, 1.0]], [[1.0f32, 0.0], [0.0, 0.0]]],
            &device,
        )
        .unwrap();
        let mask = Tensor::new(
            &[[[1.0f32, 1.0], [0.0, 0.0]], [[1.0f32, 1.0], [0.0, 0.0]]],
            &device,
        )
        .unwrap();
        let losses =
            ms2_loss(&prediction, &target, &mask, Ms2LossConfig::spectral_shape()).unwrap();
        let cosine = losses.cosine.to_scalar::<f32>().unwrap();
        // First spectrum cosine=1, second cosine=0 -> mean shape loss 0.5.
        assert!((cosine - 0.5).abs() < 1e-5);
        assert!(losses.pointwise.to_scalar::<f32>().unwrap().is_finite());
        assert!(losses.total.to_scalar::<f32>().unwrap().is_finite());
    }

    #[test]
    fn default_ms2_objective_is_exactly_legacy_raw_masked_mse() {
        let device = Device::Cpu;
        let prediction = Tensor::new(&[[[0.2f32, 0.0], [0.7, 0.3]]], &device).unwrap();
        let target = Tensor::new(&[[[0.4f32, 0.9], [0.5, 0.1]]], &device).unwrap();
        let mask = Tensor::new(&[[[1.0f32, 0.0], [1.0, 1.0]]], &device).unwrap();
        let legacy = masked_mse(&prediction, &target, &mask)
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        let configured = ms2_loss(&prediction, &target, &mask, Ms2LossConfig::default()).unwrap();
        let total = configured.total.to_scalar::<f32>().unwrap();
        let pointwise = configured.pointwise.to_scalar::<f32>().unwrap();
        assert!((total - legacy).abs() < 1e-7);
        assert!((pointwise - legacy).abs() < 1e-7);
    }

    #[test]
    fn v0137_default_preserves_raw_pointwise_calibration() {
        let config = Ms2LossConfig::spectral_shape();
        assert_eq!(config.pointwise_weight, 1.0);
        assert_eq!(config.cosine_weight, 0.25);
        assert_eq!(config.pearson_weight, 0.25);
    }

    #[test]
    fn distillation_config_round_trips_and_defaults_to_disabled() {
        let config = DistillationConfig::default();
        assert_eq!(config, serde_yaml::from_str("{}").unwrap());
        let restored: DistillationConfig =
            serde_yaml::from_str("rt_weight: 0.5\nccs_weight: 0.25\nms2_weight: 0.75\n").unwrap();
        assert_eq!(restored.rt_weight, 0.5);
        assert_eq!(restored.ccs_weight, 0.25);
        assert_eq!(restored.ms2_weight, 0.75);
    }

    #[test]
    fn inverse_distillation_averages_only_active_positions() {
        let device = Device::Cpu;
        // [batch=1, tokens=3, vocabulary=2]; position 2 is padding.
        let prediction =
            Tensor::new(&[[[1.0f32, 2.0], [3.0, 4.0], [100.0, -100.0]]], &device).unwrap();
        let teacher = Tensor::new(&[[[1.0f32, 2.0], [3.0, 6.0], [0.0, 0.0]]], &device).unwrap();
        let loss = |indices: &[u32]| {
            let active = Tensor::new(indices, &device).unwrap();
            inverse_token_distillation_loss(&prediction, Some(&teacher), &active)
                .unwrap()
                .unwrap()
                .to_scalar::<f32>()
                .unwrap()
        };
        // Only position 1 differs among active positions: (4-6)^2 / (2 positions * 2 classes).
        assert!((loss(&[0, 1]) - 1.0).abs() < 1e-6);
        assert!(
            loss(&[0, 1, 2]) > 1000.0,
            "padding would dominate if included"
        );
        let wider = Tensor::zeros((1, 4, 2), DType::F32, &device).unwrap();
        let active = Tensor::new(&[0u32], &device).unwrap();
        assert!(inverse_token_distillation_loss(&prediction, Some(&wider), &active).is_err());
    }

    #[test]
    fn teacher_mse_is_optional_and_shape_checked() {
        let device = Device::Cpu;
        let prediction = Tensor::new(&[[1.0f32], [3.0]], &device).unwrap();
        let teacher = Tensor::new(&[[0.0f32], [1.0]], &device).unwrap();
        let loss = paired_teacher_mse(&prediction, Some(&teacher))
            .unwrap()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!((loss - 2.5).abs() < 1e-6);
        assert!(paired_teacher_mse(&prediction, None).unwrap().is_none());
        assert!(
            paired_teacher_mse(&prediction, Some(&Tensor::new(&[1.0f32], &device).unwrap()))
                .is_err()
        );
    }

    mod relational_distillation {
        use super::super::residue_relational_distillation_loss;
        use candle_core::{DType, Device, Result, Tensor, Var};

        fn eye_embeddings(width: usize, device: &Device) -> Result<Tensor> {
            let mut values = vec![0.0f32; width * width];
            for index in 0..width {
                values[index * width + index] = 1.0;
            }
            Tensor::from_vec(values, (1, width, width), device)
        }

        fn mask(length: usize, valid: usize, device: &Device) -> Result<Tensor> {
            let mut values = vec![0.0f32; length];
            values[..valid].fill(1.0);
            Tensor::from_vec(values, (1, length), device)
        }

        fn assert_finite(value: &Tensor) -> Result<()> {
            let scalar = value.to_scalar::<f32>()?;
            assert!(scalar.is_finite(), "non-finite tensor scalar: {scalar}");
            Ok(())
        }

        #[test]
        fn matching_embeddings_have_zero_relational_loss_across_widths() -> Result<()> {
            let device = Device::Cpu;
            let teacher = eye_embeddings(5, &device)?;
            let student = Tensor::from_vec(
                vec![
                    1.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0,
                    0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0,
                ],
                (1, 5, 5),
                &device,
            )?;
            let loss = residue_relational_distillation_loss(
                &student,
                &teacher,
                &Tensor::ones((1, 5), DType::F32, &device)?,
            )?;
            assert_finite(&loss)?;
            assert!(loss.to_scalar::<f32>()? <= 1e-10);

            let narrow = eye_embeddings(3, &device)?;
            let mut extended = vec![0.0f32; 3 * 5];
            for row in 0..3 {
                extended[row * 5 + row] = 1.0;
            }
            let extended = Tensor::from_vec(extended, (1, 3, 5), &device)?;
            let loss = residue_relational_distillation_loss(
                &narrow,
                &extended,
                &Tensor::ones((1, 3), DType::F32, &device)?,
            )?;
            assert!(loss.to_scalar::<f32>()? <= 1e-10);
            Ok(())
        }

        #[test]
        fn jointly_permuted_embeddings_preserve_relational_loss() -> Result<()> {
            let device = Device::Cpu;
            let teacher = Tensor::from_vec(
                vec![1.0f32, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
                (1, 3, 3),
                &device,
            )?;
            let student = Tensor::from_vec(
                vec![0.0f32, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                (1, 3, 3),
                &device,
            )?;
            let loss = residue_relational_distillation_loss(
                &student,
                &teacher,
                &Tensor::ones((1, 3), DType::F32, &device)?,
            )?;
            assert!(loss.to_scalar::<f32>()? <= 1e-10);
            Ok(())
        }

        #[test]
        fn padded_embedding_values_do_not_change_valid_loss() -> Result<()> {
            let device = Device::Cpu;
            let student =
                Tensor::from_vec(vec![1.0f32, 0.0, 0.0, 1.0, 10.0, -7.0], (1, 3, 2), &device)?;
            let teacher =
                Tensor::from_vec(vec![1.0f32, 0.0, 0.0, 1.0, -99.0, 42.0], (1, 3, 2), &device)?;
            let valid = mask(3, 2, &device)?;
            let changed_student = Tensor::from_vec(
                vec![1.0f32, 0.0, 0.0, 1.0, 1.0e20, -1.0e20],
                (1, 3, 2),
                &device,
            )?;
            let changed_teacher = Tensor::from_vec(
                vec![1.0f32, 0.0, 0.0, 1.0, -1.0e20, 1.0e20],
                (1, 3, 2),
                &device,
            )?;
            let before = residue_relational_distillation_loss(&student, &teacher, &valid)?;
            let after =
                residue_relational_distillation_loss(&changed_student, &changed_teacher, &valid)?;
            assert!((before.to_scalar::<f32>()? - after.to_scalar::<f32>()?).abs() <= 1e-7);
            Ok(())
        }

        #[test]
        fn relational_loss_rejects_incompatible_shapes() -> Result<()> {
            let device = Device::Cpu;
            let student = Tensor::zeros((1, 3, 4), DType::F32, &device)?;
            let teacher = Tensor::zeros((1, 2, 5), DType::F32, &device)?;
            let residue_mask = Tensor::ones((1, 3), DType::F32, &device)?;
            assert!(
                residue_relational_distillation_loss(&student, &teacher, &residue_mask).is_err()
            );
            let teacher = Tensor::zeros((1, 3, 5), DType::F32, &device)?;
            let bad_mask = Tensor::ones((1, 2), DType::F32, &device)?;
            assert!(residue_relational_distillation_loss(&student, &teacher, &bad_mask).is_err());
            Ok(())
        }
        #[test]
        fn zero_and_all_masked_embeddings_have_finite_loss_and_student_gradient() -> Result<()> {
            let device = Device::Cpu;
            for residue_mask in [
                Tensor::ones((1, 3), DType::F32, &device)?,
                Tensor::zeros((1, 3), DType::F32, &device)?,
            ] {
                let student = Var::zeros((1, 3, 4), DType::F32, &device)?;
                let teacher = Tensor::zeros((1, 3, 6), DType::F32, &device)?;
                let loss = residue_relational_distillation_loss(
                    student.as_tensor(),
                    &teacher,
                    &residue_mask,
                )?;
                assert_finite(&loss)?;
                let gradients = loss.backward()?;
                let gradient = gradients
                    .get(student.as_tensor())
                    .expect("student gradient");
                assert_finite(&gradient.sqr()?.sum_all()?)?;
            }
            Ok(())
        }

        #[test]
        fn relational_loss_detaches_teacher_gradient() -> Result<()> {
            let device = Device::Cpu;
            let student = Var::new(&[[[1.0f32, 0.5], [0.0, 1.0]]], &device)?;
            let teacher = Var::new(&[[[1.0f32, 0.0], [0.0, 1.0]]], &device)?;
            let loss = residue_relational_distillation_loss(
                student.as_tensor(),
                teacher.as_tensor(),
                &Tensor::ones((1, 2), DType::F32, &device)?,
            )?;
            let gradients = loss.backward()?;
            assert!(gradients.get(student.as_tensor()).is_some());
            assert!(gradients.get(teacher.as_tensor()).is_none());
            Ok(())
        }
    }
}
