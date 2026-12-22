//! Heterogeneous batching and self-supervised corruption for foundation training.
//!
//! Public proteomics corpora rarely provide RT, CCS, MS2, and acquisition
//! metadata for every observation.  [`FoundationCollator`] therefore emits
//! dense tensors together with per-task masks so a mixed batch can contribute
//! only the labels it actually contains.  The same collator creates masked
//! sequence/chemistry views for self-supervised pretraining.

use super::config::FoundationConfig;
use super::data::{FoundationTrainingRecord, RetentionTimeObjective};
use super::featurize::{residue_token_id, FoundationBatch, PeptideGraphFeaturizer};
use super::loss::FoundationTargets;
use super::model::PrecursorContextBatch;
use candle_core::{DType, Device, Result, Tensor};
use serde::{Deserialize, Serialize};

/// Corruption probabilities used for masked sequence/chemistry pretraining.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(default)]
pub struct FoundationCorruptionConfig {
    /// Fraction of valid residue identities replaced by the mask/unknown token.
    pub residue_mask_probability: f32,
    /// Fraction of valid residue-local atom features zeroed for reconstruction.
    pub chemistry_mask_probability: f32,
    /// Hierarchical instrument-context dropout: each step replaces a record's instrument context
    /// with its coarser parent (model -> series -> vendor -> unknown) with this probability,
    /// repeated geometrically. Requires a structured `instrument_context`; ignored otherwise.
    #[serde(skip_serializing_if = "is_zero")]
    pub instrument_coarsen_probability: f32,
    /// Probability of replacing a record's instrument context with `unknown` outright.
    #[serde(skip_serializing_if = "is_zero")]
    pub instrument_unknown_probability: f32,
    /// Probability of hiding a record's NCE (`nce_present = 0`), independent of the instrument,
    /// so the heads also learn to predict when callers know the instrument but not the energy.
    #[serde(skip_serializing_if = "is_zero")]
    pub nce_drop_probability: f32,
    /// Probability of a fully blind view: instrument `unknown` AND NCE hidden, i.e. what a caller
    /// supplying only the peptide and charge sends. Works without a structured context too.
    #[serde(skip_serializing_if = "is_zero")]
    pub blind_probability: f32,
}

fn is_zero(value: &f32) -> bool {
    *value == 0.0
}

impl Default for FoundationCorruptionConfig {
    fn default() -> Self {
        Self {
            residue_mask_probability: 0.15,
            chemistry_mask_probability: 0.15,
            instrument_coarsen_probability: 0.0,
            instrument_unknown_probability: 0.0,
            nce_drop_probability: 0.0,
            blind_probability: 0.0,
        }
    }
}

impl FoundationCorruptionConfig {
    /// Supervised property views: no residue/chemistry masking, but the configured instrument
    /// context dropout, so RT/CCS/MS2 heads learn to predict from coarsened contexts.
    pub fn instrument_only(self) -> Self {
        Self {
            residue_mask_probability: 0.0,
            chemistry_mask_probability: 0.0,
            ..self
        }
    }

    fn validate(self) -> Result<Self> {
        if !(0.0..=1.0).contains(&self.residue_mask_probability)
            || !(0.0..=1.0).contains(&self.chemistry_mask_probability)
            || !(0.0..1.0).contains(&self.instrument_coarsen_probability)
            || !(0.0..=1.0).contains(&self.instrument_unknown_probability)
            || !(0.0..=1.0).contains(&self.nce_drop_probability)
            || !(0.0..=1.0).contains(&self.blind_probability)
        {
            candle_core::bail!("foundation corruption probabilities must be in [0, 1]");
        }
        Ok(self)
    }
}

/// Options controlling label selection and self-supervised views.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct FoundationCollatorConfig {
    /// RT target selection policy.
    pub retention_time_objective: RetentionTimeObjective,
    /// Corruption probabilities for the first training view.
    pub corruption: FoundationCorruptionConfig,
}

impl Default for FoundationCollatorConfig {
    fn default() -> Self {
        Self {
            retention_time_objective: RetentionTimeObjective::Normalized,
            corruption: FoundationCorruptionConfig::default(),
        }
    }
}

/// One tensorized training view plus all supervised/self-supervised labels.
#[derive(Debug, Clone)]
pub struct FoundationTrainingBatch {
    /// Potentially corrupted model input.
    pub input: FoundationBatch,
    /// Acquisition/precursor context.
    pub context: PrecursorContextBatch,
    /// Dense labels and masks.
    pub targets: FoundationTargets,
}

/// Pair of independently corrupted views used by the contrastive objective.
#[derive(Debug, Clone)]
pub struct FoundationTrainingViews {
    /// First view; supervised losses are normally evaluated on this view.
    pub first: FoundationTrainingBatch,
    /// Second independently corrupted view used for contrastive alignment.
    pub second: FoundationTrainingBatch,
}

/// Converts heterogeneous CPU records into Candle tensors.
#[derive(Debug, Clone)]
pub struct FoundationCollator {
    model_config: FoundationConfig,
    config: FoundationCollatorConfig,
    featurizer: PeptideGraphFeaturizer,
}

impl FoundationCollator {
    /// Construct a collator using the same shape configuration as the model.
    pub fn new(model_config: FoundationConfig, config: FoundationCollatorConfig) -> Result<Self> {
        config.corruption.validate()?;
        model_config.validate().map_err(candle_core::Error::Msg)?;
        let featurizer = PeptideGraphFeaturizer::new(model_config.clone())?;
        Ok(Self {
            model_config,
            config,
            featurizer,
        })
    }

    /// Collate one independently corrupted training view.
    pub fn collate(
        &self,
        records: &[FoundationTrainingRecord],
        device: &Device,
        seed: u64,
    ) -> Result<FoundationTrainingBatch> {
        if records.is_empty() {
            candle_core::bail!("cannot collate an empty foundation batch");
        }
        let peptidoforms: Vec<_> = records
            .iter()
            .map(|record| record.peptidoform.clone())
            .collect();
        let clean = self.featurizer.featurize(&peptidoforms, device)?;
        let chemistry_targets = mean_atom_features(&clean)?;
        let (input, masked_indices, masked_classes, chemistry_mask) =
            self.corrupt(clean, records, device, seed)?;
        // Token id zero acts as a mask token only where `residue_mask` remains
        // one, so padding and masked residues stay distinguishable.
        let context = self.context_tensors(records, device, seed)?;
        let targets = self.target_tensors(
            records,
            chemistry_targets,
            chemistry_mask,
            masked_indices,
            masked_classes,
            device,
        )?;
        Ok(FoundationTrainingBatch {
            input,
            context,
            targets,
        })
    }

    /// Collate two independent corruption views for symmetric contrastive loss.
    pub fn collate_views(
        &self,
        records: &[FoundationTrainingRecord],
        device: &Device,
        seed: u64,
    ) -> Result<FoundationTrainingViews> {
        Ok(FoundationTrainingViews {
            first: self.collate(records, device, seed)?,
            second: self.collate(records, device, seed ^ 0x9e37_79b9_7f4a_7c15)?,
        })
    }

    fn corrupt(
        &self,
        clean: FoundationBatch,
        records: &[FoundationTrainingRecord],
        device: &Device,
        seed: u64,
    ) -> Result<(
        FoundationBatch,
        Option<Tensor>,
        Option<Tensor>,
        Option<Tensor>,
    )> {
        let b = records.len();
        let l = self.model_config.max_sequence_len;
        let a = self.model_config.max_atoms_per_residue;
        let f = self.model_config.atom_feature_dim;
        let mut rng = DeterministicRng::new(seed);

        let mut residue_ids = vec![0u32; b * l];
        let mut chemistry_keep = vec![1.0f32; b * l];
        let mut chemistry_mask = vec![0.0f32; b * l];
        let mut masked_indices = Vec::<u32>::new();
        let mut masked_classes = Vec::<u32>::new();
        let mut valid_positions = Vec::<usize>::new();

        for (batch_index, record) in records.iter().enumerate() {
            for (residue_index, residue) in record.peptidoform.sequence.chars().enumerate() {
                if residue_index >= l {
                    break;
                }
                let flat_index = batch_index * l + residue_index;
                valid_positions.push(flat_index);
                let token = residue_token_id(residue) as u32;
                residue_ids[flat_index] = token;
                if rng.next_f32() < self.config.corruption.residue_mask_probability {
                    masked_indices.push(flat_index as u32);
                    masked_classes.push(token);
                    residue_ids[flat_index] = 0;
                }
                if rng.next_f32() < self.config.corruption.chemistry_mask_probability {
                    chemistry_keep[flat_index] = 0.0;
                    chemistry_mask[flat_index] = 1.0;
                }
            }
        }

        if self.config.corruption.residue_mask_probability > 0.0 && masked_indices.is_empty() {
            if let Some(&flat_index) = valid_positions.first() {
                masked_indices.push(flat_index as u32);
                masked_classes.push(residue_ids[flat_index]);
                residue_ids[flat_index] = 0;
            }
        }
        if self.config.corruption.chemistry_mask_probability > 0.0
            && !chemistry_mask.iter().any(|value| *value > 0.0)
        {
            if let Some(&flat_index) = valid_positions.first() {
                chemistry_keep[flat_index] = 0.0;
                chemistry_mask[flat_index] = 1.0;
            }
        }

        let chemistry_keep =
            Tensor::from_vec(chemistry_keep, (b, l, 1, 1), device)?.broadcast_as((b, l, a, f))?;
        let atom_features = clean.atom_features.broadcast_mul(&chemistry_keep)?;
        let residue_ids = Tensor::from_vec(residue_ids, (b, l), device)?.to_dtype(DType::U32)?;
        let chemistry_mask = if chemistry_mask.iter().any(|value| *value > 0.0) {
            Some(Tensor::from_vec(chemistry_mask, (b, l, 1), device)?)
        } else {
            None
        };
        let masked_indices = if masked_indices.is_empty() {
            None
        } else {
            Some(
                Tensor::from_vec(masked_indices.clone(), masked_indices.len(), device)?
                    .to_dtype(DType::U32)?,
            )
        };
        let masked_classes = if masked_classes.is_empty() {
            None
        } else {
            Some(
                Tensor::from_vec(masked_classes.clone(), masked_classes.len(), device)?
                    .to_dtype(DType::U32)?,
            )
        };

        Ok((
            FoundationBatch {
                atom_features,
                adjacency: clean.adjacency,
                atom_mask: clean.atom_mask,
                residue_ids,
                residue_mask: clean.residue_mask,
            },
            masked_indices,
            masked_classes,
            chemistry_mask,
        ))
    }

    fn context_tensors(
        &self,
        records: &[FoundationTrainingRecord],
        device: &Device,
        seed: u64,
    ) -> Result<PrecursorContextBatch> {
        let charge: Vec<f32> = records
            .iter()
            .map(|record| record.context.charge.unwrap_or(0) as f32)
            .collect();
        let charge_present: Vec<f32> = records
            .iter()
            .map(|record| {
                if record.context.charge.is_some() {
                    1.0
                } else {
                    0.0
                }
            })
            .collect();
        let precursor_mz: Vec<f32> = records
            .iter()
            .map(|record| record.context.precursor_mz.unwrap_or(0.0))
            .collect();
        let precursor_mz_present: Vec<f32> = records
            .iter()
            .map(|record| {
                if record.context.precursor_mz.is_some() {
                    1.0
                } else {
                    0.0
                }
            })
            .collect();
        let (instrument_ids, nce_hidden) = self.acquisition_context_with_dropout(records, seed);
        let nce: Vec<f32> = records
            .iter()
            .zip(&nce_hidden)
            .map(|(record, &hidden)| match hidden {
                true => 0.0,
                false => record.context.nce.unwrap_or(0.0),
            })
            .collect();
        let nce_present: Vec<f32> = records
            .iter()
            .zip(&nce_hidden)
            .map(|(record, &hidden)| {
                if record.context.nce.is_some() && !hidden {
                    1.0
                } else {
                    0.0
                }
            })
            .collect();
        let instrument_present: Vec<f32> = instrument_ids
            .iter()
            .map(|&id| if id > 0 { 1.0 } else { 0.0 })
            .collect();
        Ok(PrecursorContextBatch {
            charge: Tensor::from_vec(charge, records.len(), device)?,
            charge_present: Tensor::from_vec(charge_present, records.len(), device)?,
            precursor_mz: Tensor::from_vec(precursor_mz, records.len(), device)?,
            precursor_mz_present: Tensor::from_vec(precursor_mz_present, records.len(), device)?,
            nce: Tensor::from_vec(nce, records.len(), device)?,
            nce_present: Tensor::from_vec(nce_present, records.len(), device)?,
            instrument_ids: Tensor::from_vec(instrument_ids, records.len(), device)?
                .to_dtype(DType::U32)?,
            instrument_present: Tensor::from_vec(instrument_present, records.len(), device)?,
        })
    }

    /// Instrument ids (clamped to the vocabulary, with hierarchical instrument-context dropout)
    /// and per-record "NCE hidden" flags for training views. Blind views hide both. Each draw has
    /// its own RNG stream, independent of residue/chemistry corruption, so enabling NCE or blind
    /// dropout leaves the instrument dropout pattern of existing configs unchanged.
    fn acquisition_context_with_dropout(
        &self,
        records: &[FoundationTrainingRecord],
        seed: u64,
    ) -> (Vec<u32>, Vec<bool>) {
        let corruption = self.config.corruption;
        let mut ids = self.instrument_ids_with_dropout(records, seed);
        let mut blind_rng = DeterministicRng::new(seed ^ 0x6a09_e667_f3bc_c908);
        let mut nce_rng = DeterministicRng::new(seed ^ 0xbb67_ae85_84ca_a73b);
        let mut hidden = vec![false; records.len()];
        for (id, hide) in ids.iter_mut().zip(&mut hidden) {
            if corruption.blind_probability > 0.0
                && draw_hits(blind_rng.next_f32(), corruption.blind_probability)
            {
                *id = 0;
                *hide = true;
            }
            if corruption.nce_drop_probability > 0.0
                && draw_hits(nce_rng.next_f32(), corruption.nce_drop_probability)
            {
                *hide = true;
            }
        }
        (ids, hidden)
    }

    /// Instrument ids clamped to the vocabulary, with hierarchical instrument-context dropout for
    /// training views. The RNG stream is independent of residue/chemistry corruption.
    fn instrument_ids_with_dropout(
        &self,
        records: &[FoundationTrainingRecord],
        seed: u64,
    ) -> Vec<u32> {
        let max_id = self.model_config.instrument_vocab_size.saturating_sub(1) as u32;
        let corruption = self.config.corruption;
        let parents = self
            .model_config
            .instrument_context
            .as_ref()
            .map(|spec| spec.parents.as_slice())
            .filter(|_| {
                corruption.instrument_coarsen_probability > 0.0
                    || corruption.instrument_unknown_probability > 0.0
            });
        let mut rng = DeterministicRng::new(seed ^ 0x1f83_d9ab_fb41_bd6b);
        records
            .iter()
            .map(|record| {
                let mut id = record.context.instrument_id.unwrap_or(0).min(max_id);
                if let Some(parents) = parents {
                    if draw_hits(rng.next_f32(), corruption.instrument_unknown_probability) {
                        id = 0;
                    }
                    while id != 0 && rng.next_f32() < corruption.instrument_coarsen_probability {
                        id = parents[id as usize];
                    }
                }
                id
            })
            .collect()
    }

    #[allow(clippy::too_many_arguments)]
    fn target_tensors(
        &self,
        records: &[FoundationTrainingRecord],
        chemistry_targets: Tensor,
        chemistry_mask: Option<Tensor>,
        masked_indices: Option<Tensor>,
        masked_classes: Option<Tensor>,
        device: &Device,
    ) -> Result<FoundationTargets> {
        let b = records.len();
        let l = self.model_config.max_sequence_len;
        let channels = self.model_config.ms2_fragment_channels;

        let mut rt_values = vec![0.0f32; b];
        let mut rt_mask = vec![0.0f32; b];
        let mut ccs_values = vec![0.0f32; b];
        let mut ccs_mask = vec![0.0f32; b];
        let mut ms2_values = vec![0.0f32; b * (l - 1) * channels];
        let mut ms2_mask = vec![0.0f32; b * (l - 1) * channels];

        for (batch_index, record) in records.iter().enumerate() {
            // IntrinsicAndObserved trains the intrinsic head on normalized RT and keeps
            // observed RT in the record for a future LC-context head.
            let rt = self
                .config
                .retention_time_objective
                .target(&record.retention_time);
            if let Some(rt) = rt.filter(|value| value.is_finite()) {
                rt_values[batch_index] = rt;
                rt_mask[batch_index] = 1.0;
            }
            if let Some(ccs) = record.ccs.filter(|value| value.is_finite()) {
                ccs_values[batch_index] = ccs;
                ccs_mask[batch_index] = 1.0;
            }
            for fragment in &record.fragments {
                if fragment.cleavage_index >= l - 1 || fragment.channel >= channels {
                    continue;
                }
                let index =
                    (batch_index * (l - 1) + fragment.cleavage_index) * channels + fragment.channel;
                ms2_values[index] = fragment.intensity;
                ms2_mask[index] = 1.0;
            }
        }

        Ok(FoundationTargets {
            rt: mask_present(&rt_mask)
                .then(|| Tensor::from_vec(rt_values, (b, 1), device))
                .transpose()?,
            rt_mask: mask_present(&rt_mask)
                .then(|| Tensor::from_vec(rt_mask, (b, 1), device))
                .transpose()?,
            ccs: mask_present(&ccs_mask)
                .then(|| Tensor::from_vec(ccs_values, (b, 1), device))
                .transpose()?,
            ccs_mask: mask_present(&ccs_mask)
                .then(|| Tensor::from_vec(ccs_mask, (b, 1), device))
                .transpose()?,
            ms2: mask_present(&ms2_mask)
                .then(|| Tensor::from_vec(ms2_values, (b, l - 1, channels), device))
                .transpose()?,
            ms2_mask: mask_present(&ms2_mask)
                .then(|| Tensor::from_vec(ms2_mask, (b, l - 1, channels), device))
                .transpose()?,
            masked_residue_classes: masked_classes,
            masked_residue_indices: masked_indices,
            chemistry: chemistry_mask.as_ref().map(|_| chemistry_targets),
            chemistry_mask,
        })
    }
}

fn mask_present(mask: &[f32]) -> bool {
    mask.iter().any(|value| *value > 0.0)
}

fn mean_atom_features(batch: &FoundationBatch) -> Result<Tensor> {
    let sums = batch.atom_features.sum(2)?;
    let denominator = batch
        .atom_mask
        .sum(2)?
        .clamp(1.0, f64::INFINITY)?
        .unsqueeze(2)?;
    sums.broadcast_div(&denominator)
}

/// Whether a uniform draw in `[0, 1]` falls under probability `p`. The draw is always taken by
/// the caller, so RNG streams are identical for every `p`; `p >= 1` always hits even when the
/// draw is exactly 1.0, which `draw < p` would miss.
fn draw_hits(draw: f32, p: f32) -> bool {
    p >= 1.0 || draw < p
}

/// Tiny deterministic PRNG used to make corruption reproducible without adding
/// another crate dependency to `redeem-properties`.
#[derive(Debug, Clone, Copy)]
struct DeterministicRng {
    state: u64,
}

impl DeterministicRng {
    fn new(seed: u64) -> Self {
        Self {
            state: seed ^ 0xa076_1d64_78bd_642f,
        }
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    /// Uniform in `[0, 1]` inclusive: compare with [`draw_hits`], not `<`, so probability 1
    /// always hits.
    fn next_f32(&mut self) -> f32 {
        let value = (self.next_u64() >> 40) as u32;
        value as f32 / ((1u32 << 24) - 1) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::foundation::{
        FoundationModification, FragmentTarget, PeptidoformInput, RetentionTimeLabels,
        TrainingContext,
    };

    #[test]
    fn heterogeneous_labels_create_masks_instead_of_dropping_batch() {
        let config = FoundationConfig {
            max_sequence_len: 12,
            transformer_layers: 1,
            ..FoundationConfig::default()
        };
        let collator = FoundationCollator::new(
            config.clone(),
            FoundationCollatorConfig {
                corruption: FoundationCorruptionConfig {
                    residue_mask_probability: 1.0,
                    chemistry_mask_probability: 1.0,
                    ..FoundationCorruptionConfig::default()
                },
                ..FoundationCollatorConfig::default()
            },
        )
        .unwrap();
        let records = vec![
            FoundationTrainingRecord {
                peptidoform: PeptidoformInput::unmodified("PEPTIDEK"),
                retention_time: RetentionTimeLabels {
                    normalized: Some(25.0),
                    harmonized: None,
                    observed_seconds: None,
                },
                ccs: None,
                fragments: vec![FragmentTarget {
                    cleavage_index: 1,
                    channel: 0,
                    intensity: 1.0,
                    product_mz: None,
                }],
                observed_spectrum_peaks: Vec::new(),
                context: TrainingContext {
                    charge: Some(2),
                    nce: Some(27.0),
                    ..TrainingContext::default()
                },
                run_id: None,
            },
            FoundationTrainingRecord {
                peptidoform: PeptidoformInput {
                    sequence: "ACDMK".to_string(),
                    modifications: vec![FoundationModification::mass_delta(3, 15.994915)],
                },
                retention_time: RetentionTimeLabels::default(),
                ccs: Some(430.0),
                fragments: Vec::new(),
                observed_spectrum_peaks: Vec::new(),
                context: TrainingContext {
                    charge: Some(3),
                    ..TrainingContext::default()
                },
                run_id: None,
            },
        ];
        let batch = collator.collate(&records, &Device::Cpu, 1234).unwrap();
        assert_eq!(batch.targets.rt.as_ref().unwrap().dims(), &[2, 1]);
        assert_eq!(batch.targets.ccs.as_ref().unwrap().dims(), &[2, 1]);
        assert_eq!(batch.targets.ms2.as_ref().unwrap().dims(), &[2, 11, 8]);
        assert!(batch.targets.masked_residue_indices.is_some());
        assert!(batch.targets.chemistry_mask.is_some());
        assert_eq!(
            batch.context.charge_present.to_vec1::<f32>().unwrap(),
            vec![1.0, 1.0]
        );
        assert_eq!(
            batch.context.nce_present.to_vec1::<f32>().unwrap(),
            vec![1.0, 0.0]
        );
        assert_eq!(
            batch.context.instrument_present.to_vec1::<f32>().unwrap(),
            vec![0.0, 0.0]
        );
    }

    #[test]
    fn harmonized_rt_objective_uses_train_calibrated_label_without_overwriting_raw_rt() {
        let config = FoundationConfig {
            max_sequence_len: 12,
            transformer_layers: 1,
            ..FoundationConfig::default()
        };
        let collator = FoundationCollator::new(
            config,
            FoundationCollatorConfig {
                retention_time_objective: RetentionTimeObjective::Harmonized,
                corruption: FoundationCorruptionConfig {
                    residue_mask_probability: 0.0,
                    chemistry_mask_probability: 0.0,
                    ..FoundationCorruptionConfig::default()
                },
            },
        )
        .unwrap();
        let record = FoundationTrainingRecord {
            peptidoform: PeptidoformInput::unmodified("PEPTIDEK"),
            retention_time: RetentionTimeLabels {
                normalized: Some(125.0),
                harmonized: Some(52.5),
                observed_seconds: None,
            },
            ccs: None,
            fragments: Vec::new(),
            observed_spectrum_peaks: Vec::new(),
            context: TrainingContext::default(),
            run_id: None,
        };
        let batch = collator.collate(&[record], &Device::Cpu, 1).unwrap();
        assert_eq!(
            batch
                .targets
                .rt
                .as_ref()
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap(),
            vec![52.5]
        );
    }

    fn chain_spec() -> crate::foundation::acquisition_context::FoundationInstrumentContextSpec {
        // unknown <- unknown|hcd <- vendor <- series <- model
        crate::foundation::acquisition_context::FoundationInstrumentContextSpec {
            component_names: vec![
                "instrument_model".into(),
                "series".into(),
                "vendor".into(),
                "activation".into(),
            ],
            component_cardinalities: vec![2, 2, 2, 2],
            components: vec![
                vec![0, 0, 0, 0],
                vec![0, 0, 0, 1],
                vec![0, 0, 1, 1],
                vec![0, 1, 1, 1],
                vec![1, 1, 1, 1],
            ],
            parents: vec![0, 0, 1, 2, 3],
            inference_ids: Vec::new(),
        }
    }

    fn dropout_ids(coarsen: f32, unknown: f32, spec: bool) -> Vec<u32> {
        dropout_context(
            FoundationCorruptionConfig {
                instrument_coarsen_probability: coarsen,
                instrument_unknown_probability: unknown,
                ..FoundationCorruptionConfig::default()
            },
            spec,
        )
        .0
    }

    /// (instrument ids, nce_present) for 400 copies of a model-level record with NCE 27.
    fn dropout_context(corruption: FoundationCorruptionConfig, spec: bool) -> (Vec<u32>, Vec<f32>) {
        let config = FoundationConfig {
            max_sequence_len: 12,
            transformer_layers: 1,
            instrument_vocab_size: 5,
            instrument_context: spec.then(chain_spec),
            ..FoundationConfig::default()
        };
        let collator = FoundationCollator::new(
            config,
            FoundationCollatorConfig {
                corruption: corruption.instrument_only(),
                ..FoundationCollatorConfig::default()
            },
        )
        .unwrap();
        let record = FoundationTrainingRecord {
            peptidoform: PeptidoformInput::unmodified("PEPTIDEK"),
            retention_time: RetentionTimeLabels::default(),
            ccs: None,
            fragments: Vec::new(),
            observed_spectrum_peaks: Vec::new(),
            context: TrainingContext {
                instrument_id: Some(4),
                nce: Some(27.0),
                ..TrainingContext::default()
            },
            run_id: None,
        };
        let records = vec![record; 400];
        let batch = collator.collate(&records, &Device::Cpu, 7).unwrap();
        let ids = batch.context.instrument_ids.to_vec1::<u32>().unwrap();
        let present = batch.context.instrument_present.to_vec1::<f32>().unwrap();
        for (id, p) in ids.iter().zip(&present) {
            assert_eq!(*p, if *id > 0 { 1.0 } else { 0.0 });
        }
        let nce = batch.context.nce.to_vec1::<f32>().unwrap();
        let nce_present = batch.context.nce_present.to_vec1::<f32>().unwrap();
        for (v, p) in nce.iter().zip(&nce_present) {
            assert_eq!(*v, if *p > 0.0 { 27.0 } else { 0.0 });
        }
        (ids, nce_present)
    }

    #[test]
    fn nce_and_blind_dropout() {
        let none = FoundationCorruptionConfig::default();
        let (ids, nce) = dropout_context(none, true);
        assert!(ids.iter().all(|&id| id == 4) && nce.iter().all(|&p| p == 1.0));
        // NCE dropout hides only the energy.
        let (ids, nce) = dropout_context(
            FoundationCorruptionConfig {
                nce_drop_probability: 0.5,
                ..none
            },
            true,
        );
        let hidden = nce.iter().filter(|&&p| p == 0.0).count();
        assert!(
            ids.iter().all(|&id| id == 4) && (150..250).contains(&hidden),
            "{hidden}"
        );
        // Blind views hide both, also without a structured context spec.
        for spec in [true, false] {
            let (ids, nce) = dropout_context(
                FoundationCorruptionConfig {
                    blind_probability: 0.3,
                    ..none
                },
                spec,
            );
            let blind = ids.iter().filter(|&&id| id == 0).count();
            assert!((80..160).contains(&blind), "{blind}");
            for (id, p) in ids.iter().zip(&nce) {
                assert_eq!(*id == 0, *p == 0.0);
            }
        }
        // Probability 1 always hides, even for a draw of exactly 1.0.
        assert!(draw_hits(1.0, 1.0) && !draw_hits(1.0, 0.999) && draw_hits(0.5, 0.6));
        let (ids, nce) = dropout_context(
            FoundationCorruptionConfig {
                blind_probability: 1.0,
                nce_drop_probability: 1.0,
                ..none
            },
            true,
        );
        assert!(ids.iter().all(|&id| id == 0) && nce.iter().all(|&p| p == 0.0));
        // Adding NCE/blind dropout leaves the instrument-dropout stream unchanged.
        let base = FoundationCorruptionConfig {
            instrument_coarsen_probability: 0.5,
            ..none
        };
        let with_nce = FoundationCorruptionConfig {
            nce_drop_probability: 0.5,
            ..base
        };
        assert_eq!(
            dropout_context(base, true).0,
            dropout_context(with_nce, true).0
        );
    }

    #[test]
    fn instrument_context_dropout_walks_parent_chain() {
        assert!(dropout_ids(0.0, 0.0, true).iter().all(|&id| id == 4));
        assert!(dropout_ids(0.0, 1.0, true).iter().all(|&id| id == 0));
        // Without a structured spec the probabilities are ignored.
        assert!(dropout_ids(0.5, 0.5, false).iter().all(|&id| id == 4));
        let ids = dropout_ids(0.5, 0.0, true);
        let count = |v: u32| ids.iter().filter(|&&id| id == v).count();
        // Geometric coarsening: about half stay at the model, a quarter reach the series, ...
        assert!((150..250).contains(&count(4)), "{}", count(4));
        assert!((60..140).contains(&count(3)), "{}", count(3));
        assert!(count(2) + count(1) + count(0) > 40);
    }

    #[test]
    fn property_views_keep_instrument_dropout_only() {
        let property = FoundationCorruptionConfig {
            instrument_coarsen_probability: 0.3,
            instrument_unknown_probability: 0.1,
            ..FoundationCorruptionConfig::default()
        }
        .instrument_only();
        assert_eq!(property.residue_mask_probability, 0.0);
        assert_eq!(property.chemistry_mask_probability, 0.0);
        assert_eq!(property.instrument_coarsen_probability, 0.3);
        assert_eq!(property.instrument_unknown_probability, 0.1);
    }
}
