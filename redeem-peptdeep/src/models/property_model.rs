use anyhow::Result;
use std::path::Path;

use candle_core::Tensor;
use candle_nn::VarMap;
use redeem_core::predict::{PredictionInput, PredictionModel, PredictionOutput};
use redeem_nn::trainer::{BatchMetrics, Trainable};

use crate::models::{architecture::Architecture, peptide_encoder::PeptideEncoder};
use crate::utils::data_handling::PeptideData;
use crate::utils::data_handling::TargetNormalization;
use crate::utils::stats::Metrics;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PropertyKind {
    RT,
    CCS,
    MS2,
}

#[derive(Clone)]
pub struct PropertyBatch {
    pub input: Tensor,
    pub target: Tensor,
}

pub struct PropertyModel {
    architecture: Box<dyn Architecture + Send + Sync>,
    encoder: PeptideEncoder,
    kind: PropertyKind,
    normalization: TargetNormalization,
}

impl PropertyModel {
    pub fn load(
        kind: PropertyKind,
        model_path: &Path,
        constants_path: Option<&Path>,
        arch: &str,
        device: candle_core::Device,
    ) -> Result<Self> {
        let constants = match constants_path {
            Some(path) => {
                crate::utils::peptdeep_utils::parse_model_constants(path.to_str().unwrap())?
            }
            None => crate::utils::peptdeep_utils::ModelConstants::default(),
        };
        let encoder = PeptideEncoder::from_constants(device.clone(), &constants)?;

        macro_rules! build {
            ($ty:ty) => {{
                let model = <$ty>::new(model_path, constants_path, 0, 8, 4, true, device.clone())?;
                let norm = crate::models::common::stored_output_normalization(Architecture::varmap(&model), arch)
                    .unwrap_or(TargetNormalization::None);
                return Ok(Self::new(Box::new(model), encoder.clone(), kind, norm));
            }};
        }
        match arch {
            "rt_cnn_lstm" => build!(crate::models::rt_cnn_lstm_model::RTCNNLSTMModel),
            "rt_cnn_tf" => build!(crate::models::rt_cnn_transformer_model::RTCNNTFModel),
            "ccs_cnn_lstm" => build!(crate::models::ccs_cnn_lstm_model::CCSCNNLSTMModel),
            "ccs_cnn_tf" => build!(crate::models::ccs_cnn_tf_model::CCSCNNTFModel),
            "ms2_bert" => build!(crate::models::ms2_bert_model::MS2BertModel),
            _ => anyhow::bail!("unsupported model architecture: {arch}"),
        }
    }

    pub fn new(
        architecture: Box<dyn Architecture + Send + Sync>,
        encoder: PeptideEncoder,
        kind: PropertyKind,
        normalization: TargetNormalization,
    ) -> Self {
        Self {
            architecture,
            encoder,
            kind,
            normalization,
        }
    }

    pub fn param_count(&self) -> usize {
        redeem_nn::summary::param_count(self.architecture.varmap())
    }
    pub fn summary_detailed(&self) -> String {
        redeem_nn::summary::summary_detailed(
            self.architecture.varmap(),
            self.architecture.architecture_name(),
        )
    }
    pub fn summary_pretty(&self) -> String {
        redeem_nn::summary::summary_pretty(
            self.architecture.varmap(),
            self.architecture.architecture_name(),
        )
    }

    pub fn architecture(&self) -> &(dyn Architecture + Send + Sync) {
        &*self.architecture
    }
    pub fn encoder(&self) -> &PeptideEncoder {
        &self.encoder
    }
    pub fn kind(&self) -> PropertyKind {
        self.kind
    }

    pub fn forward_t(&self, input: &Tensor, train: bool) -> candle_core::Result<Tensor> {
        self.architecture.forward_t(input, train)
    }

    pub fn predict_encoded(&self, input: &Tensor) -> Result<Tensor> {
        Ok(self.forward_t(input, false)?)
    }

    pub fn predict(&self, inputs: &[PredictionInput]) -> Result<Vec<PredictionOutput>> {
        self.predict_batch(inputs)
    }

    pub fn inference(&self, inputs: &[PredictionInput]) -> Result<Vec<PredictionOutput>> {
        self.predict_batch(inputs)
    }

    pub fn inference_peptides(&self, peptides: &[PeptideData]) -> Result<Vec<PeptideData>> {
        let mut outputs = Vec::with_capacity(peptides.len());
        for peptide in peptides {
            let encoded = self.encoder.encode(
                &peptide.naked_sequence,
                &peptide.mods,
                &peptide.mod_sites,
                peptide.charge,
                peptide.nce,
                peptide.instrument.as_ref(),
            )?;
            let mut output = peptide.clone();
            match self.kind {
                PropertyKind::RT => output.retention_time = Some(self.scalar(&encoded)?),
                PropertyKind::CCS => output.ccs = Some(self.scalar(&encoded)?),
                PropertyKind::MS2 => {
                    let mut rows = self.ms2(&encoded)?;
                    rows.truncate(peptide.naked_sequence.len().saturating_sub(1));
                    output.ms2_intensities = Some(rows)
                }
            }
            outputs.push(output);
        }
        Ok(outputs)
    }
    fn scalar(&self, encoded: &Tensor) -> Result<f32> {
        let values = self.forward_t(encoded, false)?.flatten_all()?.to_vec1::<f32>()?;
        Ok(self.denormalize(values[0]))
    }

    /// Apex-scaled, min-intensity-clamped [position][8] MS2 matrix.
    fn ms2(&self, encoded: &Tensor) -> Result<Vec<Vec<f32>>> {
        let output = self.forward_t(encoded, false)?;
        let processed = crate::models::common::process_ms2_predictions(
            &output,
            self.architecture.min_pred_intensity(),
        )?;
        let mut rows = processed.to_vec3::<f32>()?.swap_remove(0);
        rows.iter_mut()
            .flatten()
            .for_each(|v| *v = self.denormalize(*v));
        Ok(rows)
    }

    fn denormalize(&self, value: f32) -> f32 {
        match self.normalization {
            TargetNormalization::None => value,
            TargetNormalization::ZScore(mean, std) => value * std + mean,
            TargetNormalization::MinMax(min, max) => value * (max - min) + min,
        }
    }

    fn prediction_modifications(input: &PredictionInput) -> (String, String) {
        let mut names = Vec::new();
        let mut sites = Vec::new();
        for modification in &input.modifications {
            let name = modification.unimod_id.map_or_else(
                || format!("mass_delta:{}", modification.mass_delta),
                |id| format!("UniMod:{id}"),
            );
            let site = match modification.site {
                redeem_core::peptide::ModificationSite::Residue(index) => index,
                redeem_core::peptide::ModificationSite::NTerm => 0,
                redeem_core::peptide::ModificationSite::CTerm => {
                    input.sequence.len().saturating_sub(1)
                }
            };
            names.push(name);
            sites.push(site.to_string());
        }
        (names.join(";"), sites.join(";"))
    }
}

impl Trainable for PropertyModel {
    type Batch = PropertyBatch;

    fn loss(&self, batch: &Self::Batch, train: bool) -> candle_core::Result<Tensor> {
        Ok(self.loss_with_metrics(batch, train)?.0)
    }

    fn varmap(&self) -> &VarMap {
        self.architecture.varmap()
    }

    /// Legacy loss (Huber for z-score targets, else L1) plus the legacy
    /// per-batch metrics: denormalized RT MAE/RMSE/R², CCS MAE/RMSE/R² and
    /// 2% accuracy on the raw targets, none for MS2.
    fn loss_with_metrics(
        &self,
        batch: &Self::Batch,
        train: bool,
    ) -> candle_core::Result<(Tensor, BatchMetrics)> {
        let prediction = self.forward_t(&batch.input, train)?.flatten_all()?;
        let target = batch.target.flatten_all()?;
        let target = if target.elem_count() == prediction.elem_count() {
            target
        } else {
            target.broadcast_as(prediction.shape())?
        };
        let diff = prediction.sub(&target)?;
        let abs = diff.abs()?;
        let loss = match self.normalization {
            TargetNormalization::ZScore(_, _) => {
                // Huber, delta = 1: 0.5 d² if |d| <= 1 else |d| - 0.5.
                let quadratic = abs.le(1.0)?.to_dtype(candle_core::DType::F32)?;
                let linear = abs.gt(1.0)?.to_dtype(candle_core::DType::F32)?;
                ((diff.sqr()? * 0.5)?.mul(&quadratic)? + (abs - 0.5)?.mul(&linear)?)?
                    .mean_all()?
            }
            _ => abs.mean_all()?,
        };
        let metrics = match self.kind {
            PropertyKind::MS2 => BatchMetrics::default(),
            kind => {
                let mut pred = prediction.to_vec1::<f32>()?;
                let mut tgt = target.to_vec1::<f32>()?;
                let accuracy = (kind == PropertyKind::CCS).then(|| {
                    let tol: Vec<f32> = tgt.iter().map(|t| t * 0.02).collect();
                    Metrics::accuracy_dynamic(&pred, &tgt, &tol)
                });
                if kind == PropertyKind::RT {
                    pred.iter_mut().for_each(|v| *v = self.denormalize(*v));
                    tgt.iter_mut().for_each(|v| *v = self.denormalize(*v));
                }
                BatchMetrics {
                    accuracy,
                    mae: Some(Metrics::mae(&pred, &tgt)),
                    rmse: Some(Metrics::rmse(&pred, &tgt)),
                    r2: Some(Metrics::r2(&pred, &tgt)),
                }
            }
        };
        Ok((loss, metrics))
    }
}

impl PredictionModel for PropertyModel {
    fn predict_batch(&self, inputs: &[PredictionInput]) -> Result<Vec<PredictionOutput>> {
        let mut outputs = Vec::with_capacity(inputs.len());
        for input in inputs {
            let (mods, sites) = Self::prediction_modifications(input);
            let sequence =
                std::sync::Arc::from(input.sequence.as_bytes().to_vec().into_boxed_slice());
            let mods = std::sync::Arc::from(mods.into_bytes().into_boxed_slice());
            let sites = std::sync::Arc::from(sites.into_bytes().into_boxed_slice());
            let encoded = self.encoder.encode(
                &sequence,
                &mods,
                &sites,
                input.charge,
                input.nce.map(|v| v as i32),
                input
                    .instrument_name
                    .as_ref()
                    .map(|s| std::sync::Arc::from(s.as_bytes().to_vec().into_boxed_slice()))
                    .as_ref(),
            )?;
            let mut prediction = PredictionOutput::default();
            match self.kind {
                PropertyKind::RT => prediction.rt = Some(self.scalar(&encoded)?),
                PropertyKind::CCS => prediction.ccs = Some(self.scalar(&encoded)?),
                PropertyKind::MS2 => prediction.ms2 = Some(self.ms2(&encoded)?),
            }
            outputs.push(prediction);
        }
        Ok(outputs)
    }
}
