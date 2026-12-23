use anyhow::Result;
use std::path::Path;

use candle_core::Tensor;
use candle_nn::VarMap;
use redeem_core::predict::{PredictionInput, PredictionModel, PredictionOutput};
use redeem_nn::trainer::Trainable;

use crate::models::{architecture::Architecture, peptide_encoder::PeptideEncoder};
use crate::utils::data_handling::PeptideData;
use crate::utils::data_handling::TargetNormalization;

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
        use crate::models::model_interface::ModelInterface;
        macro_rules! build {
            ($ty:ty) => {{
                let model = <$ty as ModelInterface>::new(
                    model_path,
                    constants_path,
                    0,
                    8,
                    4,
                    true,
                    device.clone(),
                )?;
                let encoder = PeptideEncoder::new(
                    device.clone(),
                    model.get_mod_element_count(),
                    model.get_mod_to_feature().clone(),
                );
                return Ok(Self::new(
                    Box::new(model),
                    encoder,
                    kind,
                    TargetNormalization::None,
                ));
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
            let values = self
                .forward_t(&encoded, false)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let mut output = peptide.clone();
            match self.kind {
                PropertyKind::RT => {
                    output.retention_time = values.first().copied().map(|v| self.denormalize(v))
                }
                PropertyKind::CCS => {
                    output.ccs = values.first().copied().map(|v| self.denormalize(v))
                }
                PropertyKind::MS2 => output.ms2_intensities = Some(vec![values]),
            }
            outputs.push(output);
        }
        Ok(outputs)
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
        let prediction = self.forward_t(&batch.input, train)?;
        let target = if prediction.shape() == batch.target.shape() {
            batch.target.clone()
        } else if batch.target.elem_count() == prediction.elem_count() {
            batch.target.reshape(prediction.shape())?
        } else if batch.target.elem_count() == 1 {
            batch.target.broadcast_as(prediction.shape())?
        } else {
            Tensor::zeros_like(&prediction)?
        };
        match self.normalization {
            TargetNormalization::ZScore(_, _) => {
                let diff = prediction.sub(&target)?;
                let abs = diff.abs()?;
                let quadratic = abs.le(1.0)?.to_dtype(candle_core::DType::F32)?;
                let linear = abs.gt(1.0)?.to_dtype(candle_core::DType::F32)?;
                Ok((diff
                    .sqr()?
                    .broadcast_mul(&quadratic)?
                    .broadcast_mul(
                        &Tensor::new(0.5f32, prediction.device())?
                            .broadcast_as(prediction.shape())?,
                    )?
                    .add(
                        &abs.sub(&Tensor::new(1.0f32, prediction.device())?)?
                            .broadcast_mul(&linear)?,
                    )?)
                .mean_all()?)
            }
            _ => Ok(prediction.sub(&target)?.abs()?.mean_all()?),
        }
    }

    fn varmap(&self) -> &VarMap {
        self.architecture.varmap()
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
            let output = self.forward_t(&encoded, false)?;
            let values = output.flatten_all()?.to_vec1::<f32>()?;
            let mut prediction = PredictionOutput::default();
            match self.kind {
                PropertyKind::RT => {
                    prediction.rt = values.first().copied().map(|v| self.denormalize(v))
                }
                PropertyKind::CCS => {
                    prediction.ccs = values.first().copied().map(|v| self.denormalize(v))
                }
                PropertyKind::MS2 => {
                    prediction.ms2 = Some(vec![values
                        .into_iter()
                        .map(|v| self.denormalize(v))
                        .collect()])
                }
            }
            outputs.push(prediction);
        }
        Ok(outputs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{Device, IndexOp};
    use candle_nn::VarMap;
    use redeem_core::predict::{PredictionInput, PredictionModel};
    use std::collections::HashMap;

    struct IdentityArchitecture {
        varmap: VarMap,
    }

    impl Architecture for IdentityArchitecture {
        fn forward_t(&self, input: &Tensor, _train: bool) -> candle_core::Result<Tensor> {
            Ok(input.i((.., .., 0))?.mean(1)?)
        }

        fn varmap(&self) -> &VarMap {
            &self.varmap
        }

        fn architecture_name(&self) -> &'static str {
            "identity"
        }
    }

    #[test]
    fn prediction_model_returns_property_output() {
        let device = Device::Cpu;
        let model = PropertyModel::new(
            Box::new(IdentityArchitecture {
                varmap: VarMap::new(),
            }),
            PeptideEncoder::new(device, 0, HashMap::new()),
            PropertyKind::RT,
            TargetNormalization::None,
        );
        let input = PredictionInput::unmodified("ACD");
        let output = model.predict_batch(&[input]).unwrap();
        assert_eq!(output.len(), 1);
        assert!(output[0].rt.is_some());
    }

    #[test]
    fn property_batch_loss_is_finite() {
        let device = Device::Cpu;
        let model = PropertyModel::new(
            Box::new(IdentityArchitecture {
                varmap: VarMap::new(),
            }),
            PeptideEncoder::new(device.clone(), 0, HashMap::new()),
            PropertyKind::RT,
            TargetNormalization::None,
        );
        let input = Tensor::zeros((1, 3, 1), candle_core::DType::F32, &device).unwrap();
        let target = Tensor::zeros((1,), candle_core::DType::F32, &device).unwrap();
        let loss = model
            .loss(&PropertyBatch { input, target }, true)
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(loss.is_finite());
    }
}
