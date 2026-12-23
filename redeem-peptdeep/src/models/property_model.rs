use anyhow::Result;
use candle_core::Tensor;
use candle_nn::VarMap;
use redeem_core::predict::{PredictionInput, PredictionModel, PredictionOutput};
use redeem_nn::trainer::Trainable;

use crate::models::{architecture::Architecture, peptide_encoder::PeptideEncoder};
use crate::utils::data_handling::TargetNormalization;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PropertyKind {
    RT,
    CCS,
    MS2,
}

pub struct PropertyBatch {
    pub input: Tensor,
    pub target: Tensor,
}

pub struct PropertyModel<A: Architecture> {
    architecture: A,
    encoder: PeptideEncoder,
    kind: PropertyKind,
    normalization: TargetNormalization,
}

impl<A: Architecture> PropertyModel<A> {
    pub fn new(
        architecture: A,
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

    pub fn architecture(&self) -> &A {
        &self.architecture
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

impl<A: Architecture> Trainable for PropertyModel<A> {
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

impl<A: Architecture> PredictionModel for PropertyModel<A> {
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
