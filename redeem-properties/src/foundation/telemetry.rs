//! Opt-in per-epoch training telemetry for external dashboards.
//!
//! When `FoundationTrainingConfig::telemetry` is set, training writes one JSON file per
//! selected epoch to `<output>/telemetry/epoch_NNN.json`. Each file holds:
//!
//! - per-tensor weight statistics and histograms,
//! - forward predictions against targets for a fixed, strided Validation sample
//!   (RT, CCS, per-spectrum MS2 cosine, and full MS2 matrices for the first examples),
//! - pooled encoder and contrastive peptide embeddings for that sample,
//! - inverse spectrum-to-peptide cases for a fixed sample of spectrum-bearing Validation
//!   records: teacher-forced NLL, retrieval rank and top-k among the sample, greedy
//!   generation, and the observed peaks.
//!
//! The samples are chosen once, before epoch 1, so every epoch reports the same records.
//! Files are written to a temporary name and renamed, so a watcher never reads a partial
//! file. Telemetry is diagnostic only: it runs without gradients, never changes training,
//! and a failure is reported as a warning instead of stopping the run.
//! `scripts/telemetry/foundation_trackio_sync.py` turns these files into Trackio dashboards.

use super::data::FoundationTrainingRecord;
use super::dataset::canonical_peptidoform_label;
use super::featurize::{FoundationModificationSite, PeptidoformInput};
use super::runtime::FoundationModel;
use super::spectrum::FoundationSpectrum;
use anyhow::{Context, Result};
use candle_core::{DType, Device};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};

/// Schema identifier written into every telemetry file.
pub const FOUNDATION_TELEMETRY_SCHEMA: &str = "redeem.foundation.telemetry/v1";

/// Forward MS2 channel labels, in head channel order (see `dataset::fragment_channel`).
pub const FOUNDATION_MS2_CHANNEL_LABELS: [&str; 8] =
    ["b+", "b++", "y+", "y++", "b-H2O", "y-H2O", "b-NH3", "y-NH3"];

/// Sizes of the fixed telemetry samples. Every field has a default, so `telemetry: {}`
/// enables telemetry with the defaults.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct FoundationTelemetryConfig {
    /// Write telemetry after every N-th completed epoch.
    pub every_n_epochs: usize,
    /// Validation records in the forward prediction sample.
    pub forward_records: usize,
    /// Leading forward records that also carry full observed/predicted MS2 matrices.
    pub ms2_examples: usize,
    /// Spectrum-bearing Validation records in the inverse sample.
    pub inverse_records: usize,
    /// Leading inverse records that are also greedily decoded.
    pub generation_records: usize,
    /// Retrieval candidates reported per inverse spectrum.
    pub retrieval_top_k: usize,
    /// Most intense observed peaks stored per inverse spectrum.
    pub spectrum_peaks: usize,
    /// Bins per weight histogram.
    pub histogram_bins: usize,
    /// Store peptide/spectrum embedding vectors.
    pub embeddings: bool,
}

impl Default for FoundationTelemetryConfig {
    fn default() -> Self {
        Self {
            every_n_epochs: 1,
            forward_records: 256,
            ms2_examples: 24,
            inverse_records: 128,
            generation_records: 16,
            retrieval_top_k: 5,
            spectrum_peaks: 80,
            histogram_bins: 64,
            embeddings: true,
        }
    }
}

impl FoundationTelemetryConfig {
    pub fn validate(&self) -> Result<()> {
        if self.every_n_epochs == 0 {
            anyhow::bail!("foundation telemetry.every_n_epochs must be positive");
        }
        if self.histogram_bins == 0 || self.histogram_bins > 4096 {
            anyhow::bail!("foundation telemetry.histogram_bins must be in 1..=4096");
        }
        if self.forward_records == 0 && self.inverse_records == 0 {
            anyhow::bail!(
                "foundation telemetry needs forward_records or inverse_records to be positive"
            );
        }
        Ok(())
    }
}

/// Epoch-level context passed from the training loop.
#[derive(Debug, Clone, Copy)]
pub(crate) struct TelemetryEpochContext {
    pub epoch: usize,
    pub global_update: usize,
    pub learning_rate: f64,
}

/// Fixed Validation samples and the output directory.
pub(crate) struct FoundationTelemetryWriter {
    directory: PathBuf,
    config: FoundationTelemetryConfig,
    forward: Vec<usize>,
    inverse: Vec<usize>,
    batch_size: usize,
    /// Validation's MS2 cosine epsilon, so sample cosines match `ms2_cosine_similarity`.
    cosine_epsilon: f64,
}

#[derive(Debug, Serialize)]
struct TelemetryFile<'a> {
    schema: &'static str,
    epoch: usize,
    global_update: usize,
    learning_rate: f64,
    rt_objective: String,
    ms2_channels: &'a [&'static str],
    weights: Vec<WeightSummary>,
    forward: Vec<ForwardCase>,
    forward_embeddings: Option<EmbeddingSet>,
    inverse: Vec<InverseCase>,
    inverse_embeddings: Option<EmbeddingSet>,
    /// Lanes that failed this epoch, as `lane: error`.
    errors: Vec<String>,
}

#[derive(Debug, Serialize)]
struct WeightSummary {
    name: String,
    shape: Vec<usize>,
    numel: usize,
    mean: f64,
    std: f64,
    min: f64,
    max: f64,
    abs_mean: f64,
    l2: f64,
    histogram_counts: Vec<u64>,
}

#[derive(Debug, Serialize)]
struct Modification {
    residue_index: usize,
    site: String,
    mass_delta: f32,
    unimod_id: Option<u32>,
}

#[derive(Debug, Serialize)]
struct ForwardCase {
    record_index: usize,
    peptidoform: String,
    sequence: String,
    modifications: Vec<Modification>,
    length: usize,
    charge: Option<i32>,
    nce: Option<f32>,
    instrument: Option<String>,
    rt_target: Option<f32>,
    rt_pred: Option<f32>,
    ccs_target: Option<f32>,
    ccs_pred: Option<f32>,
    ms2_cosine: Option<f64>,
    ms2_points: usize,
    /// `[cleavage_index, channel, intensity]` observed fragment targets.
    ms2_observed: Option<Vec<(usize, usize, f32)>>,
    /// Predicted intensities `[cleavage][channel]` for the peptide's real cleavages.
    ms2_predicted: Option<Vec<Vec<f32>>>,
}

#[derive(Debug, Serialize)]
struct RetrievalCandidate {
    /// Position of the candidate in this file's `inverse` list.
    case: usize,
    peptidoform: String,
    score: f32,
}

#[derive(Debug, Serialize)]
struct InverseCase {
    record_index: usize,
    peptidoform: String,
    sequence: String,
    modifications: Vec<Modification>,
    length: usize,
    charge: Option<i32>,
    precursor_mz: Option<f32>,
    nll: Option<f32>,
    /// 1-based rank of the true peptide among the sample's peptides (spectrum query).
    retrieval_rank: Option<usize>,
    retrieval_top_k: Vec<RetrievalCandidate>,
    generated: Option<String>,
    generated_sequence: Option<String>,
    generated_modifications: Option<Vec<Modification>>,
    /// `None` when not decoded; `Some(false)` also for failed decodes.
    generated_exact: Option<bool>,
    generated_il_equivalent: Option<bool>,
    generation_attempted: bool,
    /// Decoder error for a failed attempt.
    generation_error: Option<String>,
    peak_count: usize,
    /// Most intense observed peaks as `[m/z, intensity]`, sorted by m/z.
    peaks: Vec<(f32, f32)>,
}

#[derive(Debug, Serialize)]
struct EmbeddingSet {
    /// Named matrices `[sample, dim]`, rows aligned with the case list.
    matrices: Vec<(String, Vec<Vec<f32>>)>,
}

impl FoundationTelemetryWriter {
    /// Choose the fixed samples once from the Validation partition.
    pub(crate) fn new(
        output_dir: &Path,
        config: FoundationTelemetryConfig,
        records: &[FoundationTrainingRecord],
        validation_indices: &[usize],
        batch_size: usize,
        cosine_epsilon: f64,
    ) -> Result<Self> {
        config.validate()?;
        let directory = output_dir.join("telemetry");
        fs::create_dir_all(&directory)
            .with_context(|| format!("create telemetry directory {}", directory.display()))?;
        let forward = strided_sample(validation_indices, config.forward_records);
        let spectrum_bearing = validation_indices
            .iter()
            .copied()
            .filter(|&index| records.get(index).is_some_and(has_observed_spectrum))
            .collect::<Vec<_>>();
        let inverse = strided_sample(&spectrum_bearing, config.inverse_records);
        eprintln!(
            "foundation_telemetry dir={} forward_sample={} inverse_sample={} spectrum_bearing_validation={}",
            directory.display(),
            forward.len(),
            inverse.len(),
            spectrum_bearing.len()
        );
        Ok(Self {
            directory,
            config,
            forward,
            inverse,
            batch_size: batch_size.max(2),
            cosine_epsilon,
        })
    }

    pub(crate) fn should_write(&self, epoch: usize) -> bool {
        epoch > 0 && epoch % self.config.every_n_epochs == 0
    }

    /// Write one epoch file. Failures are returned so the caller can warn and continue.
    pub(crate) fn write_epoch(
        &self,
        model: &FoundationModel,
        records: &[FoundationTrainingRecord],
        context: TelemetryEpochContext,
        device: &Device,
    ) -> Result<PathBuf> {
        // Lanes fail independently: one broken lane is reported in `errors` and the
        // others are still written.
        let mut errors = Vec::new();
        let (forward, forward_embeddings) = self
            .forward_cases(model, records, device)
            .unwrap_or_else(|error| {
                errors.push(format!("forward: {error:#}"));
                (Vec::new(), None)
            });
        let (inverse, inverse_embeddings) = self
            .inverse_cases(model, records, device)
            .unwrap_or_else(|error| {
                errors.push(format!("inverse: {error:#}"));
                (Vec::new(), None)
            });
        let weights = weight_summaries(model, self.config.histogram_bins).unwrap_or_else(|error| {
            errors.push(format!("weights: {error:#}"));
            Vec::new()
        });
        let file = TelemetryFile {
            schema: FOUNDATION_TELEMETRY_SCHEMA,
            epoch: context.epoch,
            global_update: context.global_update,
            learning_rate: context.learning_rate,
            rt_objective: format!("{:?}", model.config().rt_objective),
            ms2_channels: &FOUNDATION_MS2_CHANNEL_LABELS,
            weights,
            forward,
            forward_embeddings,
            inverse,
            inverse_embeddings,
            errors,
        };
        let path = self
            .directory
            .join(format!("epoch_{:03}.json", context.epoch));
        let partial = path.with_extension("json.partial");
        fs::write(&partial, serde_json::to_vec(&file)?)
            .with_context(|| format!("write telemetry {}", partial.display()))?;
        fs::rename(&partial, &path)
            .with_context(|| format!("publish telemetry {}", path.display()))?;
        Ok(path)
    }

    fn forward_cases(
        &self,
        model: &FoundationModel,
        records: &[FoundationTrainingRecord],
        device: &Device,
    ) -> Result<(Vec<ForwardCase>, Option<EmbeddingSet>)> {
        let rt_objective = model.config().rt_objective;
        let mut cases = Vec::with_capacity(self.forward.len());
        let mut encoder = Vec::new();
        let mut projection = Vec::new();
        for chunk in self.forward.chunks(self.batch_size) {
            let owned = chunk
                .iter()
                .map(|&index| records[index].clone())
                .collect::<Vec<_>>();
            let predictions = model.predict_records(&owned)?;
            if self.config.embeddings {
                let clean = model.peptide_collator().collate(&owned, device, 0)?;
                let output = model.forward_properties_t(&clean.input, &clean.context, false)?;
                encoder.extend(output.foundation.peptide_embedding.to_vec2::<f32>()?);
                projection.extend(output.contrastive_projection.to_vec2::<f32>()?);
            }
            for ((&index, record), prediction) in chunk.iter().zip(&owned).zip(&predictions) {
                let with_matrices = cases.len() < self.config.ms2_examples;
                let (ms2_cosine, ms2_points, observed, predicted) = ms2_comparison(
                    record,
                    prediction.ms2.as_deref(),
                    with_matrices,
                    self.cosine_epsilon,
                );
                cases.push(ForwardCase {
                    record_index: index,
                    peptidoform: canonical_peptidoform_label(&record.peptidoform),
                    sequence: record.peptidoform.sequence.clone(),
                    modifications: modifications(&record.peptidoform),
                    length: record.peptidoform.sequence.chars().count(),
                    charge: record.context.charge,
                    nce: record.context.nce,
                    instrument: record.context.instrument_name.clone(),
                    rt_target: finite(rt_objective.target(&record.retention_time)),
                    rt_pred: finite(prediction.rt),
                    ccs_target: finite(record.ccs),
                    ccs_pred: finite(prediction.ccs),
                    ms2_cosine,
                    ms2_points,
                    ms2_observed: observed,
                    ms2_predicted: predicted,
                });
            }
        }
        let embeddings = (self.config.embeddings && !cases.is_empty()).then(|| EmbeddingSet {
            matrices: vec![
                ("encoder".to_string(), encoder),
                ("contrastive".to_string(), projection),
            ],
        });
        Ok((cases, embeddings))
    }

    fn inverse_cases(
        &self,
        model: &FoundationModel,
        records: &[FoundationTrainingRecord],
        device: &Device,
    ) -> Result<(Vec<InverseCase>, Option<EmbeddingSet>)> {
        if self.inverse.is_empty() {
            return Ok((Vec::new(), None));
        }
        let mut nlls = Vec::with_capacity(self.inverse.len());
        let mut peptide_projection = Vec::with_capacity(self.inverse.len());
        let mut spectrum_projection = Vec::with_capacity(self.inverse.len());
        for chunk in self.inverse.chunks(self.batch_size) {
            let owned = chunk
                .iter()
                .map(|&index| records[index].clone())
                .collect::<Vec<_>>();
            let spectra = owned
                .iter()
                .map(|record| {
                    FoundationSpectrum::from_training_record(record)
                        .context("telemetry inverse record lost its spectrum")
                })
                .collect::<Result<Vec<_>>>()?;
            let spectrum_batch = model.spectrum_collator().collate(&spectra, device)?;
            let peptides = owned
                .iter()
                .map(|record| record.peptidoform.clone())
                .collect::<Vec<_>>();
            let causal_batch = model.causal_collator().collate(&peptides, device)?;
            let clean = model.peptide_collator().collate(&owned, device, 0)?;
            let inverse_output =
                model.inverse_forward_t(&causal_batch, &spectrum_batch, &clean.context, false)?;
            nlls.extend(
                super::causal::foundation_causal_sequence_mean_nlls(
                    &inverse_output,
                    &causal_batch,
                )?
                .to_vec1::<f32>()?,
            );
            let peptide_output = model.forward_properties_t(&clean.input, &clean.context, false)?;
            peptide_projection.extend(peptide_output.contrastive_projection.to_vec2::<f32>()?);
            spectrum_projection.extend(
                model
                    .project_spectrum(&inverse_output.spectrum_embedding)?
                    .to_vec2::<f32>()?,
            );
        }

        let peptide_unit = unit_rows(&peptide_projection);
        let spectrum_unit = unit_rows(&spectrum_projection);
        let labels = self
            .inverse
            .iter()
            .map(|&index| canonical_peptidoform_label(&records[index].peptidoform))
            .collect::<Vec<_>>();
        let mut cases = Vec::with_capacity(self.inverse.len());
        for (position, &index) in self.inverse.iter().enumerate() {
            let record = &records[index];
            let (retrieval_rank, retrieval_top_k) = retrieval(
                position,
                &spectrum_unit,
                &peptide_unit,
                &labels,
                self.config.retrieval_top_k,
            );
            // A failed decode (no EOS within max_tokens, no valid token) is a wrong
            // answer, not a missing one: it counts against the generation rates.
            let attempt =
                (position < self.config.generation_records).then(|| model.generate_peptide(record));
            let generation_attempted = attempt.is_some();
            let generation_error = attempt
                .as_ref()
                .and_then(|result| result.as_ref().err())
                .map(|error| format!("{error:#}"));
            let generated = attempt.and_then(Result::ok);
            let spectrum = FoundationSpectrum::from_training_record(record)
                .context("telemetry inverse record lost its spectrum")?;
            let mut peaks = spectrum
                .peaks
                .iter()
                .map(|peak| (peak.mz, peak.intensity))
                .collect::<Vec<_>>();
            let peak_count = peaks.len();
            peaks.sort_by(|left, right| right.1.total_cmp(&left.1));
            peaks.truncate(self.config.spectrum_peaks);
            peaks.sort_by(|left, right| left.0.total_cmp(&right.0));
            cases.push(InverseCase {
                record_index: index,
                peptidoform: labels[position].clone(),
                sequence: record.peptidoform.sequence.clone(),
                modifications: modifications(&record.peptidoform),
                length: record.peptidoform.sequence.chars().count(),
                charge: record.context.charge,
                precursor_mz: finite(record.context.precursor_mz),
                nll: nlls
                    .get(position)
                    .copied()
                    .filter(|value| value.is_finite()),
                retrieval_rank,
                retrieval_top_k,
                generated_exact: generation_attempted.then(|| {
                    generated
                        .as_ref()
                        .is_some_and(|peptide| peptide.sequence == record.peptidoform.sequence)
                }),
                generated_il_equivalent: generation_attempted.then(|| {
                    generated.as_ref().is_some_and(|peptide| {
                        il_equivalent(&peptide.sequence, &record.peptidoform.sequence)
                    })
                }),
                generation_attempted,
                generation_error,
                generated: generated.as_ref().map(canonical_peptidoform_label),
                generated_sequence: generated.as_ref().map(|peptide| peptide.sequence.clone()),
                generated_modifications: generated.as_ref().map(modifications),
                peak_count,
                peaks,
            });
        }
        let embeddings = self.config.embeddings.then(|| EmbeddingSet {
            matrices: vec![
                ("peptide".to_string(), peptide_projection),
                ("spectrum".to_string(), spectrum_projection),
            ],
        });
        Ok((cases, embeddings))
    }
}

/// `n` indices spread evenly over `indices`, keeping their order.
fn strided_sample(indices: &[usize], n: usize) -> Vec<usize> {
    if indices.len() <= n {
        return indices.to_vec();
    }
    (0..n).map(|i| indices[i * indices.len() / n]).collect()
}

/// Same rule as `FoundationSpectrum::from_training_record`, without building the spectrum.
fn has_observed_spectrum(record: &FoundationTrainingRecord) -> bool {
    record.observed_spectrum_peaks.iter().any(|peak| {
        peak.mz.is_finite() && peak.mz > 0.0 && peak.intensity.is_finite() && peak.intensity > 0.0
    }) || record.fragments.iter().any(|fragment| {
        fragment
            .product_mz
            .is_some_and(|mz| mz.is_finite() && mz > 0.0)
            && fragment.intensity.is_finite()
            && fragment.intensity > 0.0
    })
}

fn finite(value: Option<f32>) -> Option<f32> {
    value.filter(|value| value.is_finite())
}

fn modifications(peptidoform: &PeptidoformInput) -> Vec<Modification> {
    peptidoform
        .modifications
        .iter()
        .map(|modification| Modification {
            residue_index: modification.residue_index,
            site: match modification.site {
                FoundationModificationSite::NTerm => "n_term".to_string(),
                FoundationModificationSite::CTerm => "c_term".to_string(),
                FoundationModificationSite::Residue(_) => "residue".to_string(),
            },
            mass_delta: modification.mass_delta,
            unimod_id: modification.unimod_id,
        })
        .collect()
}

type Ms2Comparison = (
    Option<f64>,
    usize,
    Option<Vec<(usize, usize, f32)>>,
    Option<Vec<Vec<f32>>>,
);

/// Cosine over observed (cleavage, channel) targets, matching the Validation metric.
fn ms2_comparison(
    record: &FoundationTrainingRecord,
    predicted: Option<&[Vec<f32>]>,
    with_matrices: bool,
    cosine_epsilon: f64,
) -> Ms2Comparison {
    let Some(predicted) = predicted.filter(|rows| !rows.is_empty()) else {
        return (None, 0, None, None);
    };
    let observed = record
        .fragments
        .iter()
        .filter(|fragment| {
            fragment.intensity.is_finite()
                && fragment.cleavage_index < predicted.len()
                && fragment.channel < predicted[fragment.cleavage_index].len()
        })
        .map(|fragment| {
            (
                fragment.cleavage_index,
                fragment.channel,
                fragment.intensity,
            )
        })
        .collect::<Vec<_>>();
    if observed.is_empty() {
        return (None, 0, None, None);
    }
    let (mut dot, mut predicted_norm, mut observed_norm, mut points) = (0.0, 0.0, 0.0, 0usize);
    for &(cleavage, channel, intensity) in &observed {
        let value = predicted[cleavage][channel];
        if !value.is_finite() {
            continue;
        }
        let (p, t) = (f64::from(value), f64::from(intensity));
        dot += p * t;
        predicted_norm += p * p;
        observed_norm += t * t;
        points += 1;
    }
    // Same rule as the Validation metric (`accumulate_forward_metrics`): epsilon in both
    // norms, so an all-zero prediction scores 0 instead of being dropped.
    let denominator =
        (predicted_norm + cosine_epsilon).sqrt() * (observed_norm + cosine_epsilon).sqrt();
    let cosine = (points > 0 && denominator > 0.0 && denominator.is_finite())
        .then(|| (dot / denominator).clamp(-1.0, 1.0))
        .filter(|cosine| cosine.is_finite());
    if !with_matrices {
        return (cosine, points, None, None);
    }
    let cleavages = record
        .peptidoform
        .sequence
        .chars()
        .count()
        .saturating_sub(1)
        .min(predicted.len());
    let matrix = predicted[..cleavages]
        .iter()
        .map(|row| {
            row.iter()
                .map(|value| if value.is_finite() { *value } else { 0.0 })
                .collect()
        })
        .collect();
    (cosine, points, Some(observed), Some(matrix))
}

fn unit_rows(rows: &[Vec<f32>]) -> Vec<Option<Vec<f64>>> {
    rows.iter()
        .map(|row| {
            let norm = row
                .iter()
                .map(|value| f64::from(*value).powi(2))
                .sum::<f64>()
                .sqrt();
            (norm > 0.0 && norm.is_finite())
                .then(|| row.iter().map(|value| f64::from(*value) / norm).collect())
        })
        .collect()
}

/// Rank of the true peptide for spectrum `query` and the top-k peptide candidates.
fn retrieval(
    query: usize,
    spectra: &[Option<Vec<f64>>],
    peptides: &[Option<Vec<f64>>],
    labels: &[String],
    top_k: usize,
) -> (Option<usize>, Vec<RetrievalCandidate>) {
    let Some(spectrum) = spectra.get(query).and_then(Option::as_ref) else {
        return (None, Vec::new());
    };
    let mut scores = peptides
        .iter()
        .enumerate()
        .filter_map(|(index, peptide)| {
            peptide.as_ref().map(|peptide| {
                let score = spectrum
                    .iter()
                    .zip(peptide)
                    .map(|(a, b)| a * b)
                    .sum::<f64>();
                (index, score)
            })
        })
        .collect::<Vec<_>>();
    let positive = scores
        .iter()
        .find(|(index, _)| *index == query)
        .map(|(_, score)| *score);
    let rank = positive.map(|positive| {
        1 + scores
            .iter()
            .filter(|(index, score)| *index != query && *score > positive)
            .count()
    });
    scores.sort_by(|left, right| right.1.total_cmp(&left.1));
    let candidates = scores
        .into_iter()
        .take(top_k)
        .map(|(index, score)| RetrievalCandidate {
            case: index,
            peptidoform: labels[index].clone(),
            score: score as f32,
        })
        .collect();
    (rank, candidates)
}

fn il_equivalent(left: &str, right: &str) -> bool {
    let canonical = |residue: char| if residue == 'I' { 'L' } else { residue };
    left.chars().count() == right.chars().count()
        && left
            .chars()
            .zip(right.chars())
            .all(|(a, b)| canonical(a) == canonical(b))
}

fn weight_summaries(model: &FoundationModel, bins: usize) -> Result<Vec<WeightSummary>> {
    let variables = model.varmap().data().lock().unwrap();
    let mut names = variables.keys().cloned().collect::<Vec<_>>();
    names.sort();
    let mut summaries = Vec::with_capacity(names.len());
    for name in names {
        let tensor = variables[&name].as_tensor();
        let values = tensor
            .flatten_all()?
            .to_dtype(DType::F32)?
            .to_device(&Device::Cpu)?
            .to_vec1::<f32>()?;
        summaries.push(summarize_weights(
            name,
            tensor.dims().to_vec(),
            &values,
            bins,
        ));
    }
    Ok(summaries)
}

fn summarize_weights(
    name: String,
    shape: Vec<usize>,
    values: &[f32],
    bins: usize,
) -> WeightSummary {
    let finite = values
        .iter()
        .filter(|value| value.is_finite())
        .map(|value| f64::from(*value));
    let (mut count, mut sum, mut squares, mut abs_sum) = (0usize, 0.0f64, 0.0f64, 0.0f64);
    let (mut min, mut max) = (f64::INFINITY, f64::NEG_INFINITY);
    for value in finite.clone() {
        count += 1;
        sum += value;
        squares += value * value;
        abs_sum += value.abs();
        min = min.min(value);
        max = max.max(value);
    }
    let mut histogram_counts = vec![0u64; bins];
    if count == 0 {
        return WeightSummary {
            name,
            shape,
            numel: values.len(),
            mean: f64::NAN,
            std: f64::NAN,
            min: f64::NAN,
            max: f64::NAN,
            abs_mean: f64::NAN,
            l2: f64::NAN,
            histogram_counts,
        };
    }
    let n = count as f64;
    let mean = sum / n;
    let width = (max - min) / bins as f64;
    for value in finite {
        let bin = if width > 0.0 {
            (((value - min) / width) as usize).min(bins - 1)
        } else {
            0
        };
        histogram_counts[bin] += 1;
    }
    WeightSummary {
        name,
        shape,
        numel: values.len(),
        mean,
        std: (squares / n - mean * mean).max(0.0).sqrt(),
        min,
        max,
        abs_mean: abs_sum / n,
        l2: squares.sqrt(),
        histogram_counts,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strided_sample_is_even_and_stable() {
        let indices = (0..10).collect::<Vec<_>>();
        assert_eq!(strided_sample(&indices, 5), vec![0, 2, 4, 6, 8]);
        assert_eq!(strided_sample(&indices, 20), indices);
        assert!(strided_sample(&indices, 0).is_empty());
    }

    #[test]
    fn weight_summary_histogram_covers_all_finite_values() {
        let summary = summarize_weights(
            "w".to_string(),
            vec![2, 3],
            &[-1.0, 0.0, 1.0, 1.0, f32::NAN, 3.0],
            4,
        );
        assert_eq!(summary.numel, 6);
        assert_eq!(summary.histogram_counts.iter().sum::<u64>(), 5);
        assert_eq!(summary.histogram_counts, vec![1, 1, 2, 1]);
        assert_eq!(summary.min, -1.0);
        assert_eq!(summary.max, 3.0);
        assert!((summary.mean - 0.8).abs() < 1e-12);
        let constant = summarize_weights("c".to_string(), vec![3], &[2.0; 3], 4);
        assert_eq!(constant.histogram_counts, vec![3, 0, 0, 0]);
        assert_eq!(constant.std, 0.0);
    }

    #[test]
    fn retrieval_ranks_true_peptide_and_lists_top_k() {
        let unit = |v: [f64; 2]| Some(v.to_vec());
        let spectra = vec![unit([1.0, 0.0]), unit([0.0, 1.0])];
        let peptides = vec![unit([0.6, 0.8]), unit([1.0, 0.0])];
        let labels = vec!["A".to_string(), "B".to_string()];
        let (rank, top) = retrieval(0, &spectra, &peptides, &labels, 1);
        assert_eq!(rank, Some(2));
        assert_eq!(top.len(), 1);
        assert_eq!(top[0].peptidoform, "B");
        let (rank, _) = retrieval(1, &spectra, &peptides, &labels, 2);
        assert_eq!(rank, Some(2));
    }

    #[test]
    fn ms2_cosine_matches_validation_rule_for_zero_predictions() {
        use super::super::data::{FragmentTarget, RetentionTimeLabels, TrainingContext};
        let record = FoundationTrainingRecord {
            peptidoform: PeptidoformInput::unmodified("PEPTIDEK"),
            retention_time: RetentionTimeLabels::default(),
            ccs: None,
            fragments: vec![FragmentTarget {
                cleavage_index: 1,
                channel: 0,
                intensity: 1.0,
                product_mz: None,
            }],
            observed_spectrum_peaks: Vec::new(),
            context: TrainingContext::default(),
            run_id: None,
        };
        let zeros = vec![vec![0.0f32; 8]; 7];
        let (cosine, points, observed, predicted) =
            ms2_comparison(&record, Some(zeros.as_slice()), true, 1.0e-8);
        assert_eq!(cosine, Some(0.0));
        assert_eq!(points, 1);
        assert_eq!(observed.unwrap(), vec![(1, 0, 1.0)]);
        assert_eq!(predicted.unwrap().len(), 7);
        let mut aligned = zeros.clone();
        aligned[1][0] = 0.5;
        let (cosine, _, observed, _) =
            ms2_comparison(&record, Some(aligned.as_slice()), false, 1.0e-8);
        assert!((cosine.unwrap() - 1.0).abs() < 1.0e-6);
        assert!(observed.is_none());
    }

    #[test]
    fn telemetry_config_defaults_round_trip_and_validate() {
        let config: FoundationTelemetryConfig = serde_yaml::from_str("{}").unwrap();
        assert_eq!(config, FoundationTelemetryConfig::default());
        config.validate().unwrap();
        let bad = FoundationTelemetryConfig {
            every_n_epochs: 0,
            ..FoundationTelemetryConfig::default()
        };
        assert!(bad.validate().is_err());
    }
}
