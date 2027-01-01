//! Distil a slow foundation teacher into a small, fast `Model` student.
//!
//! The teacher is any [`PredictionModel`] (for example a larger unified
//! [`super::Model`]). Its RT/CCS/MS2 predictions become the training labels,
//! so no measured data is needed: any peptide list from the application domain works. The
//! student is an ordinary [`Model`] checkpoint, loadable anywhere the production
//! loader is used (`Model::load`, the batch bridge's `--checkpoint`).
//!
//! RT is learned in the teacher's own coordinate (for example the harmonized TRAIN scale) and
//! standardized with statistics fitted on the teacher labels of the TRAIN split only.

use super::ccs_physics::{fit_foundation_ccs_physics_baseline, CcsPhysicsFitConfig};
use super::collate::{Collator, CollatorConfig, CorruptionConfig};
use super::data::{FragmentTarget, RetentionTimeObjective, TrainingRecord};
use super::loss::{
    multi_task_loss_with_ms2_config, residue_relational_distillation_loss, LossWeights,
    Ms2LossConfig,
};
use super::normalization::{
    RegressionNormalization, RegressionNormalizationStrategy, TargetNormalizationConfig,
};
use super::runtime::{
    prediction_record, CheckpointMetadata, Model, ModelConfig, PeptideBackbone, SpecialistConfig,
};
use crate::rng::SplitMix64;
use anyhow::{ensure, Context, Result};
use candle_core::{Device, Tensor};
use redeem_core::{PredictionInput, PredictionModel, PredictionOutput};
use redeem_nn::optim::{AdamW, AdamWConfig};
use serde::{Deserialize, Serialize};
use std::path::Path;

/// A small, fast student architecture (ResidueTransformer backbone, no pair grid).
///
/// Roughly 100x fewer FLOPs per peptide than the v0.52 pair backbone. Sizes are knobs:
/// widen `model_dim`/`transformer_layers` for fidelity, shrink them for speed.
pub fn small_student_config() -> ModelConfig {
    let mut config = ModelConfig::default();
    let p = &mut config.peptide;
    p.max_sequence_len = 64;
    p.max_atoms_per_residue = 24;
    p.graph_hidden_dim = 64;
    p.graph_layers = 2;
    p.model_dim = 128;
    p.num_attention_heads = 4;
    p.transformer_ff_dim = 256;
    p.transformer_layers = 3;
    p.dropout = 0.0;
    p.contrastive_dim = 32;
    config.peptide_backbone = PeptideBackbone::ResidueTransformer;
    config.specialists = SpecialistConfig {
        enabled: false,
        rt: false,
        ms2: false,
        mobility_ccs: false,
        ms2_residual_blend: false,
        ..SpecialistConfig::default()
    };
    config.auxiliary_supervision_heads = false;
    // The inverse lane is not distilled; keep it minimal so the checkpoint stays small.
    let i = &mut config.inverse;
    i.model_dim = 32;
    i.num_attention_heads = 2;
    i.feed_forward_dim = 64;
    i.spectrum_layers = 1;
    i.decoder_layers = 1;
    config
}

/// Distillation hyperparameters.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct DistillConfig {
    pub epochs: usize,
    pub batch_size: usize,
    pub learning_rate: f64,
    pub weight_decay: f64,
    /// Fraction of inputs held out (deterministic, by index) for fidelity reporting.
    pub validation_fraction: f64,
    pub seed: u64,
    /// MS2 loss mix; cosine term matches how MS2 is scored downstream.
    pub ms2_loss: Ms2LossConfig,
    /// Teacher batch size when generating labels.
    pub teacher_batch_size: usize,
    /// Per-task loss weights (RT, CCS, MS2). Defaults to 1.0 each.
    pub task_weights: [f64; 3],
    /// Weight of the relational (Gram-matrix) residue-embedding distillation term.
    /// Width-agnostic, no extra parameters; requires a live teacher. 0 disables.
    pub embedding_relational_weight: f64,
    /// Weight of the projected residue-embedding reconstruction term: a learned
    /// `[student_dim, teacher_dim]` linear map trained jointly and dropped from the
    /// saved checkpoint. Requires a live teacher. 0 disables.
    pub embedding_projection_weight: f64,
}

impl Default for DistillConfig {
    fn default() -> Self {
        Self {
            epochs: 20,
            batch_size: 64,
            learning_rate: 1e-3,
            weight_decay: 1e-4,
            validation_fraction: 0.1,
            seed: 20261111,
            ms2_loss: Ms2LossConfig {
                pointwise_weight: 1.0,
                cosine_weight: 0.5,
                pearson_weight: 0.0,
                cosine_epsilon: 1e-8,
            },
            teacher_batch_size: 1,
            task_weights: [1.0, 1.0, 1.0],
            embedding_relational_weight: 0.0,
            embedding_projection_weight: 0.0,
        }
    }
}

/// Student-vs-teacher agreement on held-out inputs.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DistillFidelity {
    pub records: usize,
    pub rt_mae: f64,
    pub rt_pearson: f64,
    pub ccs_mae: f64,
    /// Mean cosine between student and teacher MS2 over b1/b2/y1/y2 channels.
    pub ms2_core_cosine: f64,
    /// Mean relational (Gram-matrix) embedding loss on held-out records (teacher runs only).
    #[serde(default)]
    pub embedding_relational: Option<f64>,
    /// Mean projected-embedding reconstruction error on held-out records, normalized by
    /// the teacher embedding power, so 0 = perfect and 1 ≈ predicting zeros (teacher runs only).
    #[serde(default)]
    pub embedding_projection_nmse: Option<f64>,
}

/// Summary returned by [`distill_foundation_student`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DistillSummary {
    pub train_records: usize,
    pub validation_records: usize,
    pub epoch_train_loss: Vec<f64>,
    pub validation: DistillFidelity,
}

/// Teacher-labelled training records: the input peptide/context plus the teacher's
/// RT (as the harmonized target), CCS and MS2 (all 8 channels, every cleavage).
pub fn teacher_labelled_records(
    teacher: &(dyn PredictionModel + Sync),
    inputs: &[PredictionInput],
    batch_size: usize,
) -> Result<Vec<TrainingRecord>> {
    use rayon::prelude::*;
    ensure!(batch_size > 0, "teacher batch size must be positive");
    let outputs: Vec<PredictionOutput> = inputs
        .par_chunks(batch_size)
        .map(|chunk| teacher.predict_batch(chunk))
        .collect::<Result<Vec<_>>>()?
        .into_iter()
        .flatten()
        .collect();
    ensure!(
        outputs.len() == inputs.len(),
        "teacher returned a different row count"
    );
    inputs
        .iter()
        .zip(outputs)
        .map(|(input, output)| labelled_record(input, output))
        .collect()
}

/// One training record from a teacher prediction (RT as the harmonized target, CCS, and
/// all MS2 channels of every real cleavage). Shared by live and cached labelling.
pub fn labelled_record(
    input: &PredictionInput,
    output: PredictionOutput,
) -> Result<TrainingRecord> {
    let mut record = prediction_record(input)?;
    record.retention_time.harmonized = output.rt;
    record.ccs = output.ccs;
    let cleavages = input.sequence.chars().count().saturating_sub(1);
    if let Some(ms2) = output.ms2 {
        for (cleavage_index, row) in ms2.iter().take(cleavages).enumerate() {
            for (channel, &intensity) in row.iter().enumerate() {
                record.fragments.push(FragmentTarget {
                    cleavage_index,
                    channel,
                    intensity,
                    product_mz: None,
                });
            }
        }
    }
    Ok(record)
}

fn fit_standardize(values: impl Iterator<Item = f32>) -> RegressionNormalization {
    let v: Vec<f64> = values.filter(|x| x.is_finite()).map(f64::from).collect();
    let n = v.len().max(1) as f64;
    let mean = v.iter().sum::<f64>() / n;
    let sd = (v.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / n)
        .sqrt()
        .max(1e-6);
    RegressionNormalization {
        strategy: RegressionNormalizationStrategy::TrainStandardize,
        mean: Some(mean),
        standard_deviation: Some(sd),
        label_count: v.len(),
        min_standard_deviation: 1e-6,
    }
}

/// Train `student_config` on teacher labels for `inputs` and save it to `output_dir`.
///
/// Inputs are split deterministically: `round(n * validation_fraction)` evenly spread
/// inputs are held out and only used for the returned fidelity report.
pub fn distill_foundation_student(
    teacher: &(dyn PredictionModel + Sync),
    inputs: &[PredictionInput],
    student_config: ModelConfig,
    config: &DistillConfig,
    output_dir: &Path,
    device: Device,
) -> Result<DistillSummary> {
    ensure!(
        !inputs.is_empty(),
        "distillation needs at least one input peptide"
    );
    validate_distill_config(config)?;
    let records = teacher_labelled_records(teacher, inputs, config.teacher_batch_size)?;
    ensure!(
        config.embedding_relational_weight == 0.0 && config.embedding_projection_weight == 0.0,
        "embedding distillation needs a native Model teacher: call teacher_labelled_records + distill_from_records(.., Some(teacher))"
    );
    distill_from_records(records, student_config, config, output_dir, device, None)
}

/// Reject configurations that cannot train before any teacher pass runs.
fn validate_distill_config(config: &DistillConfig) -> Result<()> {
    ensure!(
        config.epochs > 0 && config.batch_size > 0,
        "epochs and batch_size must be positive"
    );
    ensure!(
        (0.0..1.0).contains(&config.validation_fraction),
        "validation_fraction must be in [0, 1)"
    );
    ensure!(
        config.task_weights.iter().all(|w| w.is_finite() && *w >= 0.0)
            && config.task_weights.iter().any(|w| *w > 0.0),
        "task_weights [rt, ccs, ms2] must be finite and nonnegative with at least one positive, got {:?}",
        config.task_weights
    );
    ensure!(
        config.embedding_relational_weight.is_finite()
            && config.embedding_relational_weight >= 0.0
            && config.embedding_projection_weight.is_finite()
            && config.embedding_projection_weight >= 0.0,
        "embedding distillation weights must be finite and nonnegative"
    );
    Ok(())
}

/// Deterministic, evenly spread hold-out of `round(n * fraction)` records, always
/// leaving at least one for training. `fraction == 0` holds out nothing.
fn validation_split(n: usize, fraction: f64) -> Vec<bool> {
    let held = ((n as f64 * fraction).round() as usize).min(n.saturating_sub(1));
    (0..n).map(|i| (i + 1) * held / n > i * held / n).collect()
}

/// Train a student on already teacher-labelled records (see [`teacher_labelled_records`]).
/// Lets callers cache the expensive teacher pass and re-run training cheaply.
///
/// `teacher` (a native unified checkpoint) enables residue-embedding distillation: the
/// relational term matches the student's residue Gram matrix to the teacher's, and the
/// projection term reconstructs the teacher embedding through a learned linear map that is
/// trained jointly but stripped from the saved checkpoint. With both weights at 0 the
/// teacher is only used to inherit the instrument vocabulary.
pub fn distill_from_records(
    records: Vec<TrainingRecord>,
    student_config: ModelConfig,
    config: &DistillConfig,
    output_dir: &Path,
    device: Device,
    teacher: Option<&Model>,
) -> Result<DistillSummary> {
    ensure!(
        !records.is_empty(),
        "distillation needs at least one labelled record"
    );
    let embedding_distillation =
        config.embedding_relational_weight > 0.0 || config.embedding_projection_weight > 0.0;
    ensure!(
        !embedding_distillation || teacher.is_some(),
        "embedding distillation weights are set but no teacher model was provided"
    );
    let n = records.len();
    // The head trains on harmonized RT labels, so the saved checkpoint must say so.
    let mut student_config = student_config;
    student_config.rt_objective = RetentionTimeObjective::Harmonized;
    validate_distill_config(config)?;
    let (mut train, mut validation) = (Vec::new(), Vec::new());
    for (r, held_out) in records
        .into_iter()
        .zip(validation_split(n, config.validation_fraction))
    {
        if held_out {
            validation.push(r)
        } else {
            train.push(r)
        }
    }
    ensure!(
        !train.is_empty(),
        "no training records after the validation split"
    );

    let mut normalization = TargetNormalizationConfig {
        rt: fit_standardize(train.iter().filter_map(|r| r.retention_time.harmonized)),
        ccs: fit_standardize(train.iter().filter_map(|r| r.ccs)),
    };
    // Give the student a frozen CCS physics prior so it only learns the peptide-specific
    // residual instead of relearning gross precursor physics (charge, charge^2, m/z, mass
    // proxy, length) from scratch. A no-pair student otherwise systematically underfits CCS
    // (observed ~-28 native offset, with error exploding at high charge where the charge^2
    // term dominates; a global affine recalibration alone cut MAE ~31->~16). Prefer the
    // teacher's own frozen prior when it has one; otherwise fit a fresh prior on the
    // student's TRAIN labels (the teacher predictions it is learning from). Either way we
    // pin the student's CCS standardization to the prior's native train statistics so the
    // native physics term and the standardized learned residual share one coordinate system.
    let inherited = teacher.and_then(|t| t.config().peptide.ccs_physics_baseline.clone());
    let physics_baseline = match inherited {
        Some(baseline) => Some(baseline),
        None => {
            let train_indices: Vec<usize> = (0..train.len()).collect();
            match fit_foundation_ccs_physics_baseline(
                &train,
                &train_indices,
                CcsPhysicsFitConfig::default(),
            ) {
                Ok(fit) => {
                    eprintln!(
                        "distill_ccs_physics source=refit train_labels={} mae_native={:?}",
                        fit.train_label_count, fit.train_metrics.mae_native
                    );
                    Some(fit.baseline)
                }
                // Too few finite CCS labels (or a chargeless corpus): keep the historical
                // head-only CCS path rather than failing an RT/MS2-focused distillation.
                Err(error) => {
                    eprintln!("distill_ccs_physics source=none reason={error}");
                    None
                }
            }
        }
    };
    if let Some(baseline) = physics_baseline {
        normalization.ccs = RegressionNormalization {
            strategy: RegressionNormalizationStrategy::TrainStandardize,
            mean: Some(baseline.target_mean_native),
            standard_deviation: Some(baseline.target_std_native),
            label_count: normalization.ccs.label_count,
            min_standard_deviation: 1e-6,
        };
        student_config.peptide.ccs_physics_baseline = Some(baseline);
    }
    // Students answer production requests with the teacher's instrument vocabulary.
    let instrument_names = teacher
        .map(|t| t.instrument_names().to_vec())
        .unwrap_or_default();
    // Size presets carry a small default instrument table; grow it to hold the
    // inherited vocabulary (the embedding table cost is negligible).
    if instrument_names.len() > student_config.peptide.instrument_vocab_size {
        student_config.peptide.instrument_vocab_size = instrument_names.len();
    }
    let student = Model::new(
        student_config.clone(),
        normalization,
        instrument_names.clone(),
        device.clone(),
    )?;
    let collator = Collator::new(
        student_config.peptide.clone(),
        CollatorConfig {
            retention_time_objective: RetentionTimeObjective::Harmonized,
            corruption: CorruptionConfig {
                residue_mask_probability: 0.0,
                chemistry_mask_probability: 0.0,
                ..CorruptionConfig::default()
            },
        },
    )?;
    // One teacher pass per record, cached: embeddings do not change across epochs.
    let teacher_train_embeddings = match (embedding_distillation, teacher) {
        (true, Some(teacher)) => Some(teacher_residue_embeddings(
            teacher,
            &train,
            &collator,
            &device,
            config.batch_size,
        )?),
        _ => None,
    };
    // The projection map must exist before the optimizer snapshots the variable set.
    let projection = if config.embedding_projection_weight > 0.0 {
        let teacher_dim = teacher
            .map(|t| t.config().peptide.model_dim)
            .unwrap_or_default();
        let student_dim = student_config.peptide.model_dim;
        Some(student.varmap().get(
            (student_dim, teacher_dim),
            "distill.embedding_projection",
            candle_nn::Init::Randn {
                mean: 0.0,
                stdev: (1.0 / student_dim as f64).sqrt(),
            },
            candle_core::DType::F32,
            &device,
        )?)
    } else {
        None
    };
    let mut optimizer = AdamW::new(
        student.varmap(),
        AdamWConfig {
            learning_rate: config.learning_rate,
            weight_decay: config.weight_decay,
            ..AdamWConfig::default()
        },
    )?;
    // Supervised distillation only: self-supervised reconstruction terms off.
    let weights = LossWeights {
        rt: config.task_weights[0],
        ccs: config.task_weights[1],
        ms2: config.task_weights[2],
        masked_residue: 0.0,
        chemistry: 0.0,
        contrastive: 0.0,
    };
    let total_steps = config.epochs * train.len().div_ceil(config.batch_size);
    let mut step = 0usize;
    let mut epoch_train_loss = Vec::with_capacity(config.epochs);
    let mut order: Vec<usize> = (0..train.len()).collect();
    for epoch in 0..config.epochs {
        // Shuffle, then sort within windows of 16 batches by length: batches stay random
        // across the epoch but hold near-equal lengths, so cropping removes most padding.
        SplitMix64(config.seed ^ epoch as u64).shuffle(&mut order);
        for window in order.chunks_mut(config.batch_size * 16) {
            window.sort_by_key(|&i| train[i].peptidoform.sequence.len());
        }
        let (mut sum, mut batches) = (0.0, 0usize);
        for chunk in order.chunks(config.batch_size) {
            let batch: Vec<_> = chunk.iter().map(|&i| train[i].clone()).collect();
            let mut collated = collator.collate(&batch, &device, 0)?;
            // Both backbones are width-agnostic (masked attention/means, positions
            // from 0, relative features normalized by the fixed training width), so
            // cropping to the batch's longest peptide is numerically faithful and
            // removes most padding from the O((4+W)^2) pair grid. Teacher KD
            // embeddings below are stacked at this same cropped width, staying aligned.
            collated = crop_to_longest(collated, &batch)?;
            let output = student.forward_properties_t(&collated.input, &collated.context, true)?;
            let targets = normalize_targets(&collated.targets, normalization)?;
            let loss =
                multi_task_loss_with_ms2_config(&output, &targets, weights, config.ms2_loss)?;
            let mut total = loss.total;
            if let Some(cache) = &teacher_train_embeddings {
                let teacher_batch = stacked_teacher_embeddings(
                    cache,
                    chunk,
                    collated.input.residue_ids.dim(1)?,
                    &device,
                )?;
                total = (total
                    + embedding_distillation_terms(
                        &output.foundation.residue_embeddings,
                        &teacher_batch,
                        &collated.input.residue_mask,
                        projection.as_ref(),
                        config,
                    )?)?;
            }
            // Cosine decay to 5% of the base learning rate.
            let progress = step as f64 / total_steps.max(1) as f64;
            let lr = config.learning_rate
                * (0.05 + 0.95 * 0.5 * (1.0 + (std::f64::consts::PI * progress).cos()));
            optimizer.set_learning_rate(lr)?;
            optimizer.backward_step(&total, Some(1.0))?;
            sum += f64::from(total.to_scalar::<f32>()?);
            batches += 1;
            step += 1;
        }
        let mean = sum / batches.max(1) as f64;
        log::info!(
            "distill epoch {}/{} train loss {mean:.5}",
            epoch + 1,
            config.epochs
        );
        epoch_train_loss.push(mean);
    }

    // Training-only scratch (the projection map) must not leak into the checkpoint.
    {
        let mut data = student
            .varmap()
            .data()
            .lock()
            .map_err(|_| anyhow::anyhow!("student VarMap lock poisoned"))?;
        data.retain(|name, _| !name.starts_with("distill."));
    }
    let mut metadata = CheckpointMetadata::new(student_config, normalization, instrument_names);
    metadata.completed_epochs = config.epochs;
    student
        .save_checkpoint(output_dir, &metadata)
        .with_context(|| format!("save distilled student to {}", output_dir.display()))?;
    let mut validation_fidelity = fidelity(&student, &validation)?;
    if embedding_distillation {
        if let Some(teacher) = teacher {
            let (relational, nmse) = validation_embedding_fidelity(
                &student,
                teacher,
                &validation,
                &collator,
                &device,
                config.batch_size,
                projection.as_ref(),
            )?;
            validation_fidelity.embedding_relational = Some(relational);
            validation_fidelity.embedding_projection_nmse = nmse;
        }
    }
    Ok(DistillSummary {
        train_records: train.len(),
        validation_records: validation.len(),
        epoch_train_loss,
        validation: validation_fidelity,
    })
}

/// A corpus record as a production prediction request: the peptidoform plus its
/// acquisition context. Used to teacher-label corpus peptides without a request YAML.
pub fn record_prediction_input(record: &TrainingRecord) -> PredictionInput {
    PredictionInput {
        sequence: record.peptidoform.sequence.clone(),
        modifications: record
            .peptidoform
            .modifications
            .iter()
            .map(|m| redeem_core::PredictionModification {
                site: m.site,
                mass_delta: m.mass_delta,
                unimod_id: m.unimod_id,
            })
            .collect(),
        charge: record.context.charge,
        precursor_mz: record.context.precursor_mz,
        nce: record.context.nce,
        instrument_id: record.context.instrument_id,
        instrument_name: record.context.instrument_name.clone(),
    }
}

/// Per-record teacher residue embeddings held as plain host floats.
///
/// The pair teacher's forward allocates a large per-batch pair grid; keeping any
/// candle `Tensor` slice of its output alive (even a `narrow`/`detach`) pins that
/// whole batch storage, so caching 2000+ batches climbs past 200 GB. Materializing
/// each slice into an owned `Vec<f32>` severs every reference to candle storage and
/// the autograd graph, bounding the cache at `sum(length) * teacher_dim * 4 bytes`.
struct TeacherEmbeddingCache {
    teacher_dim: usize,
    /// `rows[i]` is the record's `[length, teacher_dim]` embedding, row-major.
    rows: Vec<Vec<f32>>,
}

/// One teacher forward per record, returning each record's `[length, teacher_dim]`
/// residue embeddings as host floats. Batches are length-sorted so cropping removes
/// most padding.
fn teacher_residue_embeddings(
    teacher: &Model,
    records: &[TrainingRecord],
    collator: &Collator,
    device: &Device,
    batch_size: usize,
) -> Result<TeacherEmbeddingCache> {
    let mut order: Vec<usize> = (0..records.len()).collect();
    order.sort_by_key(|&i| records[i].peptidoform.sequence.chars().count());
    let mut rows: Vec<Vec<f32>> = vec![Vec::new(); records.len()];
    let mut teacher_dim = 0usize;
    for chunk in order.chunks(batch_size.max(1)) {
        let batch: Vec<_> = chunk.iter().map(|&i| records[i].clone()).collect();
        let mut collated = collator.collate(&batch, device, 0)?;
        // Only a width-agnostic backbone tolerates cropping; the pair encoder
        // requires its configured fixed width.
        if matches!(
            teacher.config().peptide_backbone,
            PeptideBackbone::ResidueTransformer
        ) {
            collated = crop_to_longest(collated, &batch)?;
        }
        let output = teacher.forward_properties_t(&collated.input, &collated.context, false)?;
        let embeddings = output.foundation.residue_embeddings.detach();
        let width = embeddings.dim(1)?;
        teacher_dim = embeddings.dim(2)?;
        // One host materialization per batch: to_vec3 copies every value out of candle
        // storage, so the batch tensor (and its pair-grid parent) frees at loop end.
        let host = embeddings.to_vec3::<f32>()?;
        for (j, &i) in chunk.iter().enumerate() {
            let length = records[i].peptidoform.sequence.chars().count().clamp(1, width);
            let mut flat = Vec::with_capacity(length * teacher_dim);
            for row in host[j].iter().take(length) {
                flat.extend_from_slice(row);
            }
            rows[i] = flat;
        }
    }
    ensure!(teacher_dim > 0, "no teacher embeddings were produced");
    for (i, row) in rows.iter().enumerate() {
        ensure!(!row.is_empty(), "no teacher embedding for record {i}");
    }
    Ok(TeacherEmbeddingCache { teacher_dim, rows })
}

/// Stack cached per-record embeddings into a zero-padded `[batch, width, teacher_dim]`
/// tensor matching the cropped student batch.
fn stacked_teacher_embeddings(
    cache: &TeacherEmbeddingCache,
    indices: &[usize],
    width: usize,
    device: &Device,
) -> Result<Tensor> {
    let dim = cache.teacher_dim;
    let mut data = vec![0f32; indices.len() * width * dim];
    for (b, &i) in indices.iter().enumerate() {
        let row = &cache.rows[i];
        let length = (row.len() / dim).min(width);
        let dst = b * width * dim;
        data[dst..dst + length * dim].copy_from_slice(&row[..length * dim]);
    }
    Ok(Tensor::from_vec(data, (indices.len(), width, dim), device)?)
}

/// Weighted relational + projected-reconstruction embedding terms for one batch.
fn embedding_distillation_terms(
    student: &Tensor,
    teacher: &Tensor,
    residue_mask: &Tensor,
    projection: Option<&Tensor>,
    config: &DistillConfig,
) -> Result<Tensor> {
    let mut term = Tensor::zeros((), student.dtype(), student.device())?;
    if config.embedding_relational_weight > 0.0 {
        let relational = residue_relational_distillation_loss(student, teacher, residue_mask)?;
        term = (term + (relational * config.embedding_relational_weight)?)?;
    }
    if config.embedding_projection_weight > 0.0 {
        let projection = projection
            .ok_or_else(|| anyhow::anyhow!("projection weight set without a projection map"))?;
        let nmse = projected_embedding_nmse(student, teacher, residue_mask, projection)?;
        term = (term + (nmse * config.embedding_projection_weight)?)?;
    }
    Ok(term)
}

/// Masked reconstruction error of `student @ projection` against the teacher embedding,
/// normalized by the teacher embedding power so the value is comparable across scales
/// (0 = perfect, ~1 = no better than predicting zeros).
fn projected_embedding_nmse(
    student: &Tensor,
    teacher: &Tensor,
    residue_mask: &Tensor,
    projection: &Tensor,
) -> Result<Tensor> {
    let (batch, width, student_dim) = student.dims3()?;
    let predicted = student
        .reshape((batch * width, student_dim))?
        .matmul(projection)?
        .reshape((batch, width, projection.dim(1)?))?;
    let mask = residue_mask.to_dtype(student.dtype())?.unsqueeze(2)?; // [B, W, 1]
    let squared_error = (predicted - teacher)?.sqr()?.broadcast_mul(&mask)?;
    let teacher_power = teacher.sqr()?.broadcast_mul(&mask)?;
    let denom = teacher_power.sum_all()?.clamp(1e-12, f64::INFINITY)?;
    Ok(squared_error.sum_all()?.div(&denom)?)
}

/// Mean relational loss and projected NMSE of the trained student on held-out records.
#[allow(clippy::too_many_arguments)]
fn validation_embedding_fidelity(
    student: &Model,
    teacher: &Model,
    records: &[TrainingRecord],
    collator: &Collator,
    device: &Device,
    batch_size: usize,
    projection: Option<&Tensor>,
) -> Result<(f64, Option<f64>)> {
    if records.is_empty() {
        return Ok((0.0, None));
    }
    let (mut relational_sum, mut nmse_sum, mut batches) = (0.0, 0.0, 0usize);
    for chunk in records.chunks(batch_size.max(1)) {
        let mut collated = collator.collate(chunk, device, 0)?;
        // Both models run the same batch, so crop only when the teacher is also
        // width-agnostic; the pair encoder requires its configured fixed width.
        if matches!(
            teacher.config().peptide_backbone,
            PeptideBackbone::ResidueTransformer
        ) {
            collated = crop_to_longest(collated, chunk)?;
        }
        let student_output =
            student.forward_properties_t(&collated.input, &collated.context, false)?;
        let teacher_output =
            teacher.forward_properties_t(&collated.input, &collated.context, false)?;
        let student_embeddings = student_output.foundation.residue_embeddings.detach();
        let teacher_embeddings = teacher_output.foundation.residue_embeddings.detach();
        relational_sum += f64::from(
            residue_relational_distillation_loss(
                &student_embeddings,
                &teacher_embeddings,
                &collated.input.residue_mask,
            )?
            .to_scalar::<f32>()?,
        );
        if let Some(projection) = projection {
            nmse_sum += f64::from(
                projected_embedding_nmse(
                    &student_embeddings,
                    &teacher_embeddings,
                    &collated.input.residue_mask,
                    projection,
                )?
                .to_scalar::<f32>()?,
            );
        }
        batches += 1;
    }
    let batches = batches.max(1) as f64;
    Ok((
        relational_sum / batches,
        projection.map(|_| nmse_sum / batches),
    ))
}

/// Crop a collated batch to its longest peptide. The student encoder is width-agnostic
/// (masked attention, masked means, position embeddings indexed from 0), so training on a
/// cropped grid learns exactly the weights a full-width grid would, at a fraction of the cost.
fn crop_to_longest(
    mut batch: super::collate::TrainingBatch,
    records: &[TrainingRecord],
) -> Result<super::collate::TrainingBatch> {
    let full = batch.input.residue_ids.dim(1)?;
    let width = records
        .iter()
        .map(|r| r.peptidoform.sequence.chars().count())
        .max()
        .unwrap_or(2)
        .clamp(2, full);
    if width == full {
        return Ok(batch);
    }
    let i = &mut batch.input;
    i.atom_features = i.atom_features.narrow(1, 0, width)?;
    i.adjacency = i.adjacency.narrow(1, 0, width)?;
    i.atom_mask = i.atom_mask.narrow(1, 0, width)?;
    i.residue_ids = i.residue_ids.narrow(1, 0, width)?;
    i.residue_mask = i.residue_mask.narrow(1, 0, width)?;
    let t = &mut batch.targets;
    t.ms2 = t
        .ms2
        .as_ref()
        .map(|v| v.narrow(1, 0, width - 1))
        .transpose()?;
    t.ms2_mask = t
        .ms2_mask
        .as_ref()
        .map(|v| v.narrow(1, 0, width - 1))
        .transpose()?;
    // Reconstruction targets are unused in distillation (zero weight); drop them.
    t.masked_residue_classes = None;
    t.masked_residue_indices = None;
    t.chemistry = None;
    t.chemistry_mask = None;
    Ok(batch)
}

fn normalize_targets(
    targets: &super::loss::Targets,
    normalization: TargetNormalizationConfig,
) -> Result<super::loss::Targets> {
    let mut t = targets.clone();
    t.rt =
        t.rt.as_ref()
            .map(|v| normalization.rt.normalize_tensor(v))
            .transpose()?;
    t.ccs = t
        .ccs
        .as_ref()
        .map(|v| normalization.ccs.normalize_tensor(v))
        .transpose()?;
    Ok(t)
}

/// Student-vs-teacher agreement on teacher-labelled `records`.
pub fn fidelity(student: &Model, records: &[TrainingRecord]) -> Result<DistillFidelity> {
    if records.is_empty() {
        return Ok(DistillFidelity::default());
    }
    let mut rt = Vec::new();
    let mut ccs_err = Vec::new();
    let mut cosines = Vec::new();
    for chunk in records.chunks(64) {
        for (record, pred) in chunk.iter().zip(student.predict_records(chunk)?) {
            if let (Some(t), Some(p)) = (record.retention_time.harmonized, pred.rt) {
                rt.push((f64::from(t), f64::from(p)));
            }
            if let (Some(t), Some(p)) = (record.ccs, pred.ccs) {
                ccs_err.push((f64::from(t) - f64::from(p)).abs());
            }
            if let Some(ms2) = pred.ms2 {
                let (mut dot, mut tt, mut pp) = (0.0, 0.0, 0.0);
                for f in record.fragments.iter().filter(|f| f.channel < 4) {
                    let p = f64::from(ms2[f.cleavage_index][f.channel]);
                    let t = f64::from(f.intensity);
                    dot += p * t;
                    tt += t * t;
                    pp += p * p;
                }
                if tt > 0.0 && pp > 0.0 {
                    cosines.push(dot / (tt.sqrt() * pp.sqrt()));
                }
            }
        }
    }
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len().max(1) as f64;
    let rt_mae = mean(&rt.iter().map(|(t, p)| (t - p).abs()).collect::<Vec<_>>());
    let (mt, mp) = (
        mean(&rt.iter().map(|x| x.0).collect::<Vec<_>>()),
        mean(&rt.iter().map(|x| x.1).collect::<Vec<_>>()),
    );
    let cov: f64 = rt.iter().map(|(t, p)| (t - mt) * (p - mp)).sum();
    let vt: f64 = rt.iter().map(|(t, _)| (t - mt).powi(2)).sum();
    let vp: f64 = rt.iter().map(|(_, p)| (p - mp).powi(2)).sum();
    Ok(DistillFidelity {
        records: records.len(),
        rt_mae,
        embedding_relational: None,
        embedding_projection_nmse: None,
        rt_pearson: if vt > 0.0 && vp > 0.0 {
            cov / (vt * vp).sqrt()
        } else {
            0.0
        },
        ccs_mae: mean(&ccs_err),
        ms2_core_cosine: mean(&cosines),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Deterministic toy teacher: RT and CCS from length, flat MS2.
    struct Toy(AtomicUsize);
    impl PredictionModel for Toy {
        fn predict_batch(&self, inputs: &[PredictionInput]) -> Result<Vec<PredictionOutput>> {
            self.0.fetch_add(inputs.len(), Ordering::SeqCst);
            Ok(inputs
                .iter()
                .map(|i| {
                    let l = i.sequence.len() as f32;
                    PredictionOutput {
                        rt: Some(10.0 + 2.0 * l),
                        ccs: Some(300.0 + 5.0 * l),
                        ms2: Some(vec![vec![0.5, 0.1, 0.3, 0.2, 0.0, 0.0, 0.0, 0.0]; 63]),
                    }
                })
                .collect())
        }
    }

    fn input(seq: &str) -> PredictionInput {
        let mut i = PredictionInput::unmodified(seq);
        i.charge = Some(2);
        i
    }

    /// Cropping the student to the batch's longest peptide must not change predictions:
    /// a short peptide alone (cropped) equals the same peptide batched with a long one.
    #[test]
    fn student_inference_is_width_invariant() {
        let mut cfg = small_student_config();
        cfg.peptide.model_dim = 32;
        cfg.peptide.transformer_ff_dim = 64;
        cfg.peptide.transformer_layers = 2;
        cfg.peptide.graph_hidden_dim = 16;
        let model = Model::new(
            cfg,
            TargetNormalizationConfig::default(),
            Vec::new(),
            Device::Cpu,
        )
        .unwrap();
        let short = input("PEPTIDEK");
        let long = input("ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQR");
        let alone = model.predict_batch(&[short.clone()]).unwrap();
        let mixed = model.predict_batch(&[short, long]).unwrap();
        let (a, m) = (&alone[0], &mixed[0]);
        assert!((a.rt.unwrap() - m.rt.unwrap()).abs() < 1e-5);
        assert!((a.ccs.unwrap() - m.ccs.unwrap()).abs() < 1e-4);
        let diff = a
            .ms2
            .as_ref()
            .unwrap()
            .iter()
            .flatten()
            .zip(m.ms2.as_ref().unwrap().iter().flatten())
            .map(|(x, y)| (x - y).abs())
            .fold(0f32, f32::max);
        assert!(diff < 1e-5, "ms2 diff {diff}");
        assert_eq!(a.ms2.as_ref().unwrap().len(), 63);
    }

    #[test]
    fn pair_encoder_is_width_invariant() {
        // Cropped-vs-full numerical equivalence for the residue-pair backbone:
        // running a peptide cropped to its own length must match running it in a
        // batch padded to a longer peptide. This proves the width-agnostic pair
        // encoder (sliced position table, fixed-denom relative features,
        // per-width narrow) banks the O((4+W)^2) speedup without touching
        // accuracy.
        let mut cfg = small_student_config();
        cfg.peptide_backbone = PeptideBackbone::ResiduePairTaskTokens;
        cfg.peptide.max_sequence_len = 40;
        cfg.peptide.pair_dim = Some(16);
        cfg.peptide.pair_ff_dim = Some(32);
        cfg.peptide.model_dim = 48;
        cfg.peptide.num_attention_heads = 4;
        cfg.peptide.transformer_ff_dim = 64;
        cfg.peptide.transformer_layers = 2;
        cfg.peptide.graph_hidden_dim = 16;
        cfg.peptide.graph_layers = 1;
        let model = Model::new(
            cfg,
            TargetNormalizationConfig::default(),
            Vec::new(),
            Device::Cpu,
        )
        .unwrap();
        // short cropped to width 8; same peptide in a batch cropped to width 35.
        let short = input("PEPTIDEK");
        let long = input("ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQR");
        let alone = model.predict_batch(&[short.clone()]).unwrap();
        let mixed = model.predict_batch(&[short, long]).unwrap();
        let (a, m) = (&alone[0], &mixed[0]);
        assert!(
            (a.rt.unwrap() - m.rt.unwrap()).abs() < 1e-4,
            "rt {} vs {}",
            a.rt.unwrap(),
            m.rt.unwrap()
        );
        assert!(
            (a.ccs.unwrap() - m.ccs.unwrap()).abs() < 1e-4,
            "ccs {} vs {}",
            a.ccs.unwrap(),
            m.ccs.unwrap()
        );
        let diff = a
            .ms2
            .as_ref()
            .unwrap()
            .iter()
            .flatten()
            .zip(m.ms2.as_ref().unwrap().iter().flatten())
            .map(|(x, y)| (x - y).abs())
            .fold(0f32, f32::max);
        assert!(diff < 1e-4, "ms2 diff {diff}");
        // MS2 is padded back to the fixed-width fragment count regardless of crop.
        assert_eq!(a.ms2.as_ref().unwrap().len(), 39);
    }

    #[test]
    fn labels_carry_teacher_predictions() {
        let toy = Toy(AtomicUsize::new(0));
        let r = teacher_labelled_records(&toy, &[input("PEPTIDEK")], 1).unwrap();
        assert_eq!(r[0].retention_time.harmonized, Some(26.0));
        assert_eq!(r[0].ccs, Some(340.0));
        // 7 cleavages x 8 channels, no padding rows.
        assert_eq!(r[0].fragments.len(), 7 * 8);
        assert!(r[0].fragments.iter().all(|f| f.cleavage_index < 7));
    }

    #[test]
    fn validation_split_honors_fraction_and_keeps_training_rows() {
        let held = |n, f| validation_split(n, f).iter().filter(|h| **h).count();
        assert_eq!(held(100, 0.8), 80);
        assert_eq!(held(100, 0.1), 10);
        assert_eq!(held(100, 0.0), 0);
        assert_eq!(held(3, 0.9), 2);
        assert_eq!(held(1, 0.5), 0);
        let split = validation_split(10, 0.3);
        assert_eq!(split, validation_split(10, 0.3));
        assert!(split[..5].contains(&true) && split[5..].contains(&true));
    }

    #[test]
    fn invalid_task_weights_are_rejected() {
        for weights in [[-1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [f64::NAN, 1.0, 1.0]] {
            let config = DistillConfig {
                task_weights: weights,
                ..Default::default()
            };
            let error = validate_distill_config(&config).unwrap_err();
            assert!(error.to_string().contains("task_weights"), "{error}");
        }
        let config = DistillConfig {
            task_weights: [1.0, 0.0, 0.0],
            ..Default::default()
        };
        validate_distill_config(&config).unwrap();
    }

    #[test]
    fn embedding_distillation_trains_and_keeps_checkpoint_clean() {
        // Teacher: production-shaped - fixed-width pair backbone with an instrument
        // vocabulary larger than the student preset's table. Student: narrower,
        // width-agnostic. The embedding terms must train finitely across the width
        // gap and the projection scratch must not reach the saved checkpoint.
        let mut teacher_cfg = small_student_config();
        teacher_cfg.peptide_backbone = PeptideBackbone::ResiduePairTaskTokens;
        teacher_cfg.peptide.max_sequence_len = 16;
        teacher_cfg.peptide.pair_dim = Some(16);
        teacher_cfg.peptide.pair_ff_dim = Some(32);
        teacher_cfg.peptide.instrument_vocab_size = 32;
        teacher_cfg.peptide.model_dim = 48;
        teacher_cfg.peptide.transformer_ff_dim = 64;
        teacher_cfg.peptide.transformer_layers = 1;
        teacher_cfg.peptide.graph_hidden_dim = 16;
        teacher_cfg.peptide.graph_layers = 1;
        teacher_cfg.rt_objective = RetentionTimeObjective::Harmonized;
        let instrument_names: Vec<String> = std::iter::once("unknown".to_string())
            .chain((1..20).map(|i| format!("instrument{i}")))
            .collect();
        let teacher = Model::new(
            teacher_cfg,
            TargetNormalizationConfig::default(),
            instrument_names,
            Device::Cpu,
        )
        .unwrap();
        let inputs: Vec<_> = ["PEPTIDEK", "ACDEFGHIK", "LVNELTEFAK", "GLAGLGDVAEVR"]
            .iter()
            .cycle()
            .take(16)
            .map(|s| input(s))
            .collect();
        let records = teacher_labelled_records(&teacher, &inputs, 4).unwrap();
        let mut student_cfg = small_student_config();
        student_cfg.peptide.max_sequence_len = 16;
        student_cfg.peptide.model_dim = 32;
        student_cfg.peptide.transformer_ff_dim = 48;
        student_cfg.peptide.transformer_layers = 1;
        student_cfg.peptide.graph_hidden_dim = 16;
        student_cfg.peptide.graph_layers = 1;
        let dir =
            std::env::temp_dir().join(format!("redeem-distill-embed-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let config = DistillConfig {
            epochs: 2,
            batch_size: 8,
            embedding_relational_weight: 0.25,
            embedding_projection_weight: 0.5,
            ..Default::default()
        };
        let summary = distill_from_records(
            records,
            student_cfg,
            &config,
            &dir,
            Device::Cpu,
            Some(&teacher),
        )
        .unwrap();
        assert!(summary.epoch_train_loss.iter().all(|l| l.is_finite()));
        let relational = summary.validation.embedding_relational.unwrap();
        let nmse = summary.validation.embedding_projection_nmse.unwrap();
        assert!(relational.is_finite() && relational >= 0.0);
        assert!(nmse.is_finite() && nmse >= 0.0);
        // The checkpoint must load, carry the teacher's instrument vocabulary, and hold
        // no training-only projection tensors.
        let loaded = Model::load(&dir, Device::Cpu).unwrap();
        assert_eq!(loaded.instrument_names(), teacher.instrument_names());
        // The inherited vocabulary outgrew the student preset's table (16), so the
        // saved config must carry the grown capacity.
        assert!(loaded.config().peptide.instrument_vocab_size >= 20);
        let names: Vec<String> = {
            let data = loaded.varmap().data().lock().unwrap();
            data.keys().cloned().collect()
        };
        assert!(
            names.iter().all(|n| !n.starts_with("distill.")),
            "{names:?}"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn student_inherits_teacher_ccs_physics_baseline() {
        // A teacher that carries a frozen CCS physics prior must hand it to the student
        // verbatim, and the student's CCS standardization must be pinned to the baseline's
        // own train statistics so the native physics term and the learned residual share
        // one coordinate system. Without this the student relearns gross precursor physics
        // from scratch and underfits CCS.
        use super::super::config::CcsPhysicsBaselineConfig;
        let baseline = CcsPhysicsBaselineConfig {
            coefficients_native: [320.0, 180.0, -40.0, 60.0, 25.0, 12.0, 0.0, 0.0],
            target_mean_native: 450.0,
            target_std_native: 55.0,
        };
        let mut teacher_cfg = small_student_config();
        teacher_cfg.peptide.max_sequence_len = 16;
        teacher_cfg.peptide.transformer_layers = 1;
        teacher_cfg.peptide.graph_layers = 1;
        teacher_cfg.rt_objective = RetentionTimeObjective::Harmonized;
        teacher_cfg.peptide.ccs_physics_baseline = Some(baseline.clone());
        let teacher = Model::new(
            teacher_cfg,
            TargetNormalizationConfig::default(),
            vec!["unknown".to_string()],
            Device::Cpu,
        )
        .unwrap();
        let inputs: Vec<_> = ["PEPTIDEK", "ACDEFGHIK", "LVNELTEFAK", "GLAGLGDVAEVR"]
            .iter()
            .cycle()
            .take(16)
            .map(|s| input(s))
            .collect();
        let records = teacher_labelled_records(&teacher, &inputs, 4).unwrap();
        let mut student_cfg = small_student_config();
        student_cfg.peptide.max_sequence_len = 16;
        student_cfg.peptide.transformer_layers = 1;
        student_cfg.peptide.graph_layers = 1;
        // The student preset has no baseline of its own; it must come from the teacher.
        assert!(student_cfg.peptide.ccs_physics_baseline.is_none());
        let dir = std::env::temp_dir()
            .join(format!("redeem-distill-ccs-physics-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let config = DistillConfig {
            epochs: 1,
            batch_size: 8,
            ..Default::default()
        };
        distill_from_records(records, student_cfg, &config, &dir, Device::Cpu, Some(&teacher))
            .unwrap();
        let loaded = Model::load(&dir, Device::Cpu).unwrap();
        // The frozen prior reaches the saved checkpoint unchanged.
        assert_eq!(loaded.config().peptide.ccs_physics_baseline, Some(baseline.clone()));
        // CCS standardization is pinned to the baseline's own train statistics.
        let ccs = loaded.target_normalization().ccs;
        assert_eq!(ccs.mean, Some(baseline.target_mean_native));
        assert_eq!(ccs.standard_deviation, Some(baseline.target_std_native));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn student_without_teacher_baseline_refits_its_own_ccs_physics_prior() {
        // When the teacher carries no CCS physics prior (the production averaged teacher
        // leaves it null), the student must fit a fresh prior on its own training labels so
        // it still only learns the residual, and the CCS standardization must be pinned to
        // the fitted prior's native statistics.
        let mut teacher_cfg = small_student_config();
        teacher_cfg.peptide.max_sequence_len = 16;
        teacher_cfg.peptide.transformer_layers = 1;
        teacher_cfg.peptide.graph_layers = 1;
        teacher_cfg.rt_objective = RetentionTimeObjective::Harmonized;
        assert!(teacher_cfg.peptide.ccs_physics_baseline.is_none());
        let teacher = Model::new(
            teacher_cfg,
            TargetNormalizationConfig::default(),
            vec!["unknown".to_string()],
            Device::Cpu,
        )
        .unwrap();
        // Synthesize teacher labels with real CCS variance (an untrained toy teacher emits
        // near-constant CCS, which a physics fit correctly refuses; the production 135k
        // teacher has ample variance). Distinct charges exercise the charge/charge^2 columns.
        let specs = [
            ("PEPTIDEK", 2, 410.0f32),
            ("ACDEFGHIK", 3, 520.0),
            ("LVNELTEFAK", 2, 445.0),
            ("GLAGLGDVAEVR", 4, 690.0),
        ];
        let records = specs
            .iter()
            .cycle()
            .take(24)
            .enumerate()
            .map(|(k, (seq, charge, ccs))| {
                let mut i = input(seq);
                i.charge = Some(*charge);
                let output = PredictionOutput {
                    rt: Some(10.0 + k as f32),
                    ccs: Some(*ccs + (k % 5) as f32),
                    ms2: None,
                };
                labelled_record(&i, output)
            })
            .collect::<Result<Vec<_>>>()
            .unwrap();
        let mut student_cfg = small_student_config();
        student_cfg.peptide.max_sequence_len = 16;
        student_cfg.peptide.transformer_layers = 1;
        student_cfg.peptide.graph_layers = 1;
        let dir = std::env::temp_dir().join(format!(
            "redeem-distill-ccs-refit-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let config = DistillConfig {
            epochs: 1,
            batch_size: 8,
            ..Default::default()
        };
        distill_from_records(records, student_cfg, &config, &dir, Device::Cpu, Some(&teacher))
            .unwrap();
        let loaded = Model::load(&dir, Device::Cpu).unwrap();
        let baseline = loaded
            .config()
            .peptide
            .ccs_physics_baseline
            .clone()
            .expect("student must refit a CCS physics prior when the teacher has none");
        assert!(baseline.coefficients_native.iter().all(|c| c.is_finite()));
        assert!(baseline.target_std_native > 0.0);
        // CCS standardization is pinned to the fitted prior's statistics.
        let ccs = loaded.target_normalization().ccs;
        assert_eq!(ccs.mean, Some(baseline.target_mean_native));
        assert_eq!(ccs.standard_deviation, Some(baseline.target_std_native));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn student_with_attention_heads_trains_and_round_trips() {
        // The opt-in attention MS2 head (cross-cleavage) and attention CCS head (residue
        // self-attention before pooling) must train finitely and survive a checkpoint round
        // trip with their config flags and parameters intact.
        let mut teacher_cfg = small_student_config();
        teacher_cfg.peptide.max_sequence_len = 16;
        teacher_cfg.peptide.transformer_layers = 1;
        teacher_cfg.peptide.graph_layers = 1;
        teacher_cfg.rt_objective = RetentionTimeObjective::Harmonized;
        let teacher = Model::new(
            teacher_cfg,
            TargetNormalizationConfig::default(),
            vec!["unknown".to_string()],
            Device::Cpu,
        )
        .unwrap();
        let inputs: Vec<_> = ["PEPTIDEK", "ACDEFGHIK", "LVNELTEFAK", "GLAGLGDVAEVR"]
            .iter()
            .cycle()
            .take(16)
            .map(|s| input(s))
            .collect();
        let records = teacher_labelled_records(&teacher, &inputs, 4).unwrap();
        let mut student_cfg = small_student_config();
        student_cfg.peptide.max_sequence_len = 16;
        student_cfg.peptide.transformer_layers = 1;
        student_cfg.peptide.graph_layers = 1;
        student_cfg.peptide.ms2_head_attention_layers = 1;
        student_cfg.peptide.ms2_context_dropout = 0.5;
        student_cfg.peptide.ccs_head_attention_layers = 1;
        let dir = std::env::temp_dir()
            .join(format!("redeem-distill-attn-heads-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let config = DistillConfig {
            epochs: 2,
            batch_size: 8,
            ..Default::default()
        };
        let summary =
            distill_from_records(records, student_cfg, &config, &dir, Device::Cpu, Some(&teacher))
                .unwrap();
        assert!(summary.epoch_train_loss.iter().all(|l| l.is_finite()));
        let loaded = Model::load(&dir, Device::Cpu).unwrap();
        assert_eq!(loaded.config().peptide.ms2_head_attention_layers, 1);
        assert_eq!(loaded.config().peptide.ccs_head_attention_layers, 1);
        let names: Vec<String> = {
            let data = loaded.varmap().data().lock().unwrap();
            data.keys().cloned().collect()
        };
        assert!(
            names.iter().any(|n| n.contains("heads.ms2_attention")),
            "missing ms2 attention params: {names:?}"
        );
        assert!(
            names.iter().any(|n| n.contains("heads.ccs_attention")),
            "missing ccs attention params: {names:?}"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn embedding_weights_require_a_teacher_model() {
        let toy = Toy(AtomicUsize::new(0));
        let records = teacher_labelled_records(&toy, &[input("PEPTIDEK")], 1).unwrap();
        let config = DistillConfig {
            embedding_relational_weight: 0.25,
            ..Default::default()
        };
        let error = distill_from_records(
            records,
            small_student_config(),
            &config,
            Path::new("/nonexistent"),
            Device::Cpu,
            None,
        )
        .unwrap_err();
        assert!(error.to_string().contains("no teacher"), "{error}");
        for bad in [f64::NAN, -0.5] {
            let config = DistillConfig {
                embedding_projection_weight: bad,
                ..Default::default()
            };
            assert!(validate_distill_config(&config).is_err());
        }
    }

    #[test]
    fn tiny_student_learns_teacher_and_round_trips() {
        let seqs = [
            "PEPTIDEK",
            "ACDEFGHIK",
            "LVNELTEFAK",
            "GLAGLGDVAEVR",
            "YICDNQDTISSK",
            "HLVDEPQNLIK",
            "QTALVELLK",
            "SAEGLDASASLR",
            "AEFVEVTK",
            "LSQKFPK",
        ];
        let inputs: Vec<_> = seqs.iter().cycle().take(40).map(|s| input(s)).collect();
        let mut cfg = small_student_config();
        cfg.peptide.model_dim = 32;
        cfg.peptide.transformer_ff_dim = 64;
        cfg.peptide.transformer_layers = 1;
        cfg.peptide.graph_hidden_dim = 16;
        cfg.peptide.graph_layers = 1;
        let dir = std::env::temp_dir().join(format!("redeem-distill-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let d = DistillConfig {
            epochs: 30,
            batch_size: 8,
            learning_rate: 3e-3,
            ..Default::default()
        };
        let summary = distill_foundation_student(
            &Toy(AtomicUsize::new(0)),
            &inputs,
            cfg,
            &d,
            &dir,
            Device::Cpu,
        )
        .unwrap();
        assert!(summary.epoch_train_loss.last().unwrap() < &summary.epoch_train_loss[0]);
        let loaded = Model::load(&dir, Device::Cpu).unwrap();
        // The head trained on harmonized RT, whatever objective the caller passed.
        assert_eq!(
            loaded.config().rt_objective,
            RetentionTimeObjective::Harmonized
        );
        let out = loaded.predict_batch(&[input("PEPTIDEK")]).unwrap();
        assert!(out[0].rt.unwrap().is_finite() && out[0].ccs.unwrap().is_finite());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn pair_student_trains_with_width_crop() {
        // The pair backbone is now cropped to the batch's longest peptide during
        // training (batches here are <=12 residues, max_sequence_len 20), so this
        // exercises the cropped forward AND backward pass for the O((4+W)^2) grid.
        // Loss must decrease and the checkpoint must round-trip to finite outputs.
        let seqs = [
            "PEPTIDEK", "ACDEFGHIK", "LVNELTEFAK", "GLAGLGDVAEVR", "YICDNQDTISSK",
            "HLVDEPQNLIK", "QTALVELLK", "SAEGLDASASLR", "AEFVEVTK", "LSQKFPK",
        ];
        let inputs: Vec<_> = seqs.iter().cycle().take(40).map(|s| input(s)).collect();
        let mut cfg = small_student_config();
        cfg.peptide_backbone = PeptideBackbone::ResiduePairTaskTokens;
        cfg.peptide.max_sequence_len = 20;
        cfg.peptide.pair_dim = Some(16);
        cfg.peptide.pair_ff_dim = Some(32);
        cfg.peptide.model_dim = 32;
        cfg.peptide.num_attention_heads = 4;
        cfg.peptide.transformer_ff_dim = 64;
        cfg.peptide.transformer_layers = 1;
        cfg.peptide.graph_hidden_dim = 16;
        cfg.peptide.graph_layers = 1;
        let dir = std::env::temp_dir()
            .join(format!("redeem-distill-pair-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let d = DistillConfig {
            epochs: 20,
            batch_size: 8,
            learning_rate: 3e-3,
            ..Default::default()
        };
        let summary = distill_foundation_student(
            &Toy(AtomicUsize::new(0)),
            &inputs,
            cfg,
            &d,
            &dir,
            Device::Cpu,
        )
        .unwrap();
        assert!(
            summary.epoch_train_loss.last().unwrap() < &summary.epoch_train_loss[0],
            "pair-student loss did not decrease: {:?}",
            summary.epoch_train_loss
        );
        let loaded = Model::load(&dir, Device::Cpu).unwrap();
        let out = loaded.predict_batch(&[input("PEPTIDEK")]).unwrap();
        assert!(out[0].rt.unwrap().is_finite() && out[0].ccs.unwrap().is_finite());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
