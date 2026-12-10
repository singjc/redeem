//! Distil a slow foundation teacher into a small, fast `FoundationModel` student.
//!
//! The teacher is any [`PredictionModel`] (for example a larger unified
//! [`super::FoundationModel`]). Its RT/CCS/MS2 predictions become the training labels,
//! so no measured data is needed: any peptide list from the application domain works. The
//! student is an ordinary [`FoundationModel`] checkpoint, loadable anywhere the production
//! loader is used (`FoundationModel::load`, the batch bridge's `--checkpoint`).
//!
//! RT is learned in the teacher's own coordinate (for example the harmonized TRAIN scale) and
//! standardized with statistics fitted on the teacher labels of the TRAIN split only.

use super::collate::{FoundationCollator, FoundationCollatorConfig, FoundationCorruptionConfig};
use super::data::{FoundationTrainingRecord, FragmentTarget, RetentionTimeObjective};
use super::loss::{
    multi_task_loss_with_ms2_config, FoundationLossWeights, FoundationMs2LossConfig,
};
use super::normalization::{
    FoundationRegressionNormalization, FoundationRegressionNormalizationStrategy,
    FoundationTargetNormalizationConfig,
};
use super::optimizer::{FoundationAdamW, FoundationAdamWConfig};
use super::runtime::{
    prediction_record, FoundationCheckpointMetadata, FoundationModel, FoundationModelConfig,
    FoundationPeptideBackbone, FoundationSpecialistConfig,
};
use crate::models::model_interface::{PredictionInput, PredictionModel, PredictionOutput};
use anyhow::{ensure, Context, Result};
use candle_core::Device;
use serde::{Deserialize, Serialize};
use std::path::Path;

/// A small, fast student architecture (ResidueTransformer backbone, no pair grid).
///
/// Roughly 100x fewer FLOPs per peptide than the v0.52 pair backbone. Sizes are knobs:
/// widen `model_dim`/`transformer_layers` for fidelity, shrink them for speed.
pub fn small_student_config() -> FoundationModelConfig {
    let mut config = FoundationModelConfig::default();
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
    config.peptide_backbone = FoundationPeptideBackbone::ResidueTransformer;
    config.specialists = FoundationSpecialistConfig {
        enabled: false,
        rt: false,
        ms2: false,
        mobility_ccs: false,
        ms2_residual_blend: false,
        ..FoundationSpecialistConfig::default()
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
pub struct FoundationDistillConfig {
    pub epochs: usize,
    pub batch_size: usize,
    pub learning_rate: f64,
    pub weight_decay: f64,
    /// Fraction of inputs held out (deterministic, by index) for fidelity reporting.
    pub validation_fraction: f64,
    pub seed: u64,
    /// MS2 loss mix; cosine term matches how MS2 is scored downstream.
    pub ms2_loss: FoundationMs2LossConfig,
    /// Teacher batch size when generating labels.
    pub teacher_batch_size: usize,
    /// Per-task loss weights (RT, CCS, MS2). Defaults to 1.0 each.
    pub task_weights: [f64; 3],
}

impl Default for FoundationDistillConfig {
    fn default() -> Self {
        Self {
            epochs: 20,
            batch_size: 64,
            learning_rate: 1e-3,
            weight_decay: 1e-4,
            validation_fraction: 0.1,
            seed: 20261111,
            ms2_loss: FoundationMs2LossConfig {
                pointwise_weight: 1.0,
                cosine_weight: 0.5,
                pearson_weight: 0.0,
                cosine_epsilon: 1e-8,
            },
            teacher_batch_size: 1,
            task_weights: [1.0, 1.0, 1.0],
        }
    }
}

/// Student-vs-teacher agreement on held-out inputs.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct FoundationDistillFidelity {
    pub records: usize,
    pub rt_mae: f64,
    pub rt_pearson: f64,
    pub ccs_mae: f64,
    /// Mean cosine between student and teacher MS2 over b1/b2/y1/y2 channels.
    pub ms2_core_cosine: f64,
}

/// Summary returned by [`distill_foundation_student`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FoundationDistillSummary {
    pub train_records: usize,
    pub validation_records: usize,
    pub epoch_train_loss: Vec<f64>,
    pub validation: FoundationDistillFidelity,
}

/// Teacher-labelled training records: the input peptide/context plus the teacher's
/// RT (as the harmonized target), CCS and MS2 (all 8 channels, every cleavage).
pub fn teacher_labelled_records(
    teacher: &(dyn PredictionModel + Sync),
    inputs: &[PredictionInput],
    batch_size: usize,
) -> Result<Vec<FoundationTrainingRecord>> {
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
) -> Result<FoundationTrainingRecord> {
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

fn fit_standardize(values: impl Iterator<Item = f32>) -> FoundationRegressionNormalization {
    let v: Vec<f64> = values.filter(|x| x.is_finite()).map(f64::from).collect();
    let n = v.len().max(1) as f64;
    let mean = v.iter().sum::<f64>() / n;
    let sd = (v.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / n)
        .sqrt()
        .max(1e-6);
    FoundationRegressionNormalization {
        strategy: FoundationRegressionNormalizationStrategy::TrainStandardize,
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
    student_config: FoundationModelConfig,
    config: &FoundationDistillConfig,
    output_dir: &Path,
    device: Device,
) -> Result<FoundationDistillSummary> {
    ensure!(
        !inputs.is_empty(),
        "distillation needs at least one input peptide"
    );
    validate_distill_config(config)?;
    let records = teacher_labelled_records(teacher, inputs, config.teacher_batch_size)?;
    distill_from_records(records, student_config, config, output_dir, device)
}

/// Reject configurations that cannot train before any teacher pass runs.
fn validate_distill_config(config: &FoundationDistillConfig) -> Result<()> {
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
pub fn distill_from_records(
    records: Vec<FoundationTrainingRecord>,
    student_config: FoundationModelConfig,
    config: &FoundationDistillConfig,
    output_dir: &Path,
    device: Device,
) -> Result<FoundationDistillSummary> {
    ensure!(
        !records.is_empty(),
        "distillation needs at least one labelled record"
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

    let normalization = FoundationTargetNormalizationConfig {
        rt: fit_standardize(train.iter().filter_map(|r| r.retention_time.harmonized)),
        ccs: fit_standardize(train.iter().filter_map(|r| r.ccs)),
    };
    let student = FoundationModel::new(
        student_config.clone(),
        normalization,
        Vec::new(),
        device.clone(),
    )?;
    let collator = FoundationCollator::new(
        student_config.peptide.clone(),
        FoundationCollatorConfig {
            retention_time_objective: RetentionTimeObjective::Harmonized,
            corruption: FoundationCorruptionConfig {
                residue_mask_probability: 0.0,
                chemistry_mask_probability: 0.0,
                ..FoundationCorruptionConfig::default()
            },
        },
    )?;
    let mut optimizer = FoundationAdamW::new(
        student.varmap(),
        FoundationAdamWConfig {
            learning_rate: config.learning_rate,
            weight_decay: config.weight_decay,
            ..FoundationAdamWConfig::default()
        },
    )?;
    // Supervised distillation only: self-supervised reconstruction terms off.
    let weights = FoundationLossWeights {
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
        shuffle(&mut order, config.seed ^ epoch as u64);
        for window in order.chunks_mut(config.batch_size * 16) {
            window.sort_by_key(|&i| train[i].peptidoform.sequence.len());
        }
        let (mut sum, mut batches) = (0.0, 0usize);
        for chunk in order.chunks(config.batch_size) {
            let batch: Vec<_> = chunk.iter().map(|&i| train[i].clone()).collect();
            let collated = crop_to_longest(collator.collate(&batch, &device, 0)?, &batch)?;
            let output = student.forward_properties_t(&collated.input, &collated.context, true)?;
            let targets = normalize_targets(&collated.targets, normalization)?;
            let loss =
                multi_task_loss_with_ms2_config(&output, &targets, weights, config.ms2_loss)?;
            // Cosine decay to 5% of the base learning rate.
            let progress = step as f64 / total_steps.max(1) as f64;
            let lr = config.learning_rate
                * (0.05 + 0.95 * 0.5 * (1.0 + (std::f64::consts::PI * progress).cos()));
            optimizer.set_learning_rate(lr)?;
            optimizer.backward_step(&loss.total, Some(1.0))?;
            sum += f64::from(loss.total.to_scalar::<f32>()?);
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

    let mut metadata = FoundationCheckpointMetadata::new(student_config, normalization, Vec::new());
    metadata.completed_epochs = config.epochs;
    student
        .save_checkpoint(output_dir, &metadata)
        .with_context(|| format!("save distilled student to {}", output_dir.display()))?;
    let validation_fidelity = fidelity(&student, &validation)?;
    Ok(FoundationDistillSummary {
        train_records: train.len(),
        validation_records: validation.len(),
        epoch_train_loss,
        validation: validation_fidelity,
    })
}

/// Crop a collated batch to its longest peptide. The student encoder is width-agnostic
/// (masked attention, masked means, position embeddings indexed from 0), so training on a
/// cropped grid learns exactly the weights a full-width grid would, at a fraction of the cost.
fn crop_to_longest(
    mut batch: super::collate::FoundationTrainingBatch,
    records: &[FoundationTrainingRecord],
) -> Result<super::collate::FoundationTrainingBatch> {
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
    targets: &super::loss::FoundationTargets,
    normalization: FoundationTargetNormalizationConfig,
) -> Result<super::loss::FoundationTargets> {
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
pub fn fidelity(
    student: &FoundationModel,
    records: &[FoundationTrainingRecord],
) -> Result<FoundationDistillFidelity> {
    if records.is_empty() {
        return Ok(FoundationDistillFidelity::default());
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
    Ok(FoundationDistillFidelity {
        records: records.len(),
        rt_mae,
        rt_pearson: if vt > 0.0 && vp > 0.0 {
            cov / (vt * vp).sqrt()
        } else {
            0.0
        },
        ccs_mae: mean(&ccs_err),
        ms2_core_cosine: mean(&cosines),
    })
}

fn shuffle(values: &mut [usize], seed: u64) {
    // SplitMix64 Fisher-Yates: deterministic without a new dependency.
    let mut state = seed;
    let mut next = || {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    };
    for i in (1..values.len()).rev() {
        values.swap(i, (next() % (i as u64 + 1)) as usize);
    }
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
        let model = FoundationModel::new(
            cfg,
            FoundationTargetNormalizationConfig::default(),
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
            let config = FoundationDistillConfig {
                task_weights: weights,
                ..Default::default()
            };
            let error = validate_distill_config(&config).unwrap_err();
            assert!(error.to_string().contains("task_weights"), "{error}");
        }
        let config = FoundationDistillConfig {
            task_weights: [1.0, 0.0, 0.0],
            ..Default::default()
        };
        validate_distill_config(&config).unwrap();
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
        let d = FoundationDistillConfig {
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
        let loaded = FoundationModel::load(&dir, Device::Cpu).unwrap();
        // The head trained on harmonized RT, whatever objective the caller passed.
        assert_eq!(
            loaded.config().rt_objective,
            RetentionTimeObjective::Harmonized
        );
        let out = loaded.predict_batch(&[input("PEPTIDEK")]).unwrap();
        assert!(out[0].rt.unwrap().is_finite() && out[0].ccs.unwrap().is_finite());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
