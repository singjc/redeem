use anyhow::Result;
use std::path::Path;

use candle_core::Tensor;
use candle_nn::VarMap;
use redeem_core::predict::{PredictionInput, PredictionModel, PredictionOutput};
use redeem_nn::trainer::{BatchMetrics, Trainable};

use crate::models::{architecture::Architecture, peptide_encoder::PeptideEncoder};
use crate::utils::data_handling::TargetNormalization;
use crate::utils::data_handling::{PeptideBatchData, PeptideData};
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
                let norm = crate::models::common::stored_output_normalization(
                    Architecture::varmap(&model),
                    arch,
                )
                .unwrap_or(TargetNormalization::None);
                return Ok(Self::new(Box::new(model), encoder.clone(), kind, norm));
            }};
        }
        match arch {
            #[cfg(feature = "legacy-peptdeep-models")]
            "rt_cnn_lstm" => build!(crate::models::rt_cnn_lstm_model::RTCNNLSTMModel),
            "rt_cnn_tf" => build!(crate::models::rt_cnn_transformer_model::RTCNNTFModel),
            #[cfg(feature = "legacy-peptdeep-models")]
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

    /// Predict all `peptides` in one zero-padded batch. MS2 matrices keep the
    /// padded `[max_len - 1][8]` shape (Python `predict` semantics).
    pub fn predict_peptides(&self, peptides: &[PeptideData]) -> Result<Vec<PeptideData>> {
        self.run_batch(peptides, false)
    }

    /// Predict in zero-padded chunks of `batch_size`. MS2 matrices are
    /// truncated to `len - 1` positions (CLI inference semantics).
    pub fn inference_peptides(
        &self,
        peptides: &[PeptideData],
        batch_size: usize,
    ) -> Result<Vec<PeptideData>> {
        use rayon::prelude::*;
        log::info!(
            "Performing inference on {} peptide features ({} batches)",
            peptides.len(),
            peptides.len().div_ceil(batch_size)
        );
        let progress = redeem_progress::bar(peptides.len() as u64, "[inference] Batch:");
        let batches = peptides
            .par_chunks(batch_size)
            .map(|chunk| {
                let mut out = self.run_batch(chunk, true)?;
                for peptide in &mut out {
                    let len = peptide.naked_sequence.len().saturating_sub(1);
                    if let Some(rows) = &mut peptide.ms2_intensities {
                        rows.truncate(len);
                    }
                }
                Ok(out)
            })
            .collect::<Result<Vec<_>>>()?;
        let outputs: Vec<PeptideData> = batches
            .into_iter()
            .flatten()
            .inspect(|_| progress.inc(1))
            .collect();
        progress.finish();
        Ok(outputs)
    }

    /// Predicts `peptides`. AlphaPeptDeep's CNN-LSTM models run their LSTM over padding, so, as
    /// in AlphaPeptDeep, they get one forward pass per peptide length; other models get one
    /// padded pass. Length groups encode the same optional channels as the whole input would.
    fn run_batch(
        &self,
        peptides: &[PeptideData],
        gate_instruments: bool,
    ) -> Result<Vec<PeptideData>> {
        if !self.architecture.architecture_name().ends_with("_cnn_lstm") {
            return self.run_padded(peptides, gate_instruments);
        }
        let all = |has: fn(&PeptideData) -> bool| peptides.iter().all(has);
        let charges = all(|p| p.charge.is_some());
        let nces = all(|p| p.nce.is_some());
        let instruments = !gate_instruments || all(|p| p.instrument.is_some());
        let mut by_len = std::collections::BTreeMap::<usize, Vec<usize>>::new();
        for (i, p) in peptides.iter().enumerate() {
            by_len.entry(p.naked_sequence.len()).or_default().push(i);
        }
        let mut out = peptides.to_vec();
        for rows in by_len.values() {
            let group: Vec<PeptideData> = rows
                .iter()
                .map(|&i| {
                    let mut p = peptides[i].clone();
                    p.charge = p.charge.filter(|_| charges);
                    p.nce = p.nce.filter(|_| nces);
                    p.instrument = p.instrument.filter(|_| instruments);
                    p
                })
                .collect();
            for (&i, p) in rows.iter().zip(self.run_padded(&group, gate_instruments)?) {
                out[i].retention_time = p.retention_time;
                out[i].ccs = p.ccs;
            }
        }
        Ok(out)
    }

    /// One padded forward pass. Charges, NCEs and (if `gate_instruments`)
    /// instruments are only encoded when every peptide in the batch has one.
    fn run_padded(
        &self,
        peptides: &[PeptideData],
        gate_instruments: bool,
    ) -> Result<Vec<PeptideData>> {
        let input = self.encode(&PeptideBatchData::from(peptides), gate_instruments)?;
        let output = self.forward_t(&input, false)?;
        let mut out = peptides.to_vec();
        match self.kind {
            PropertyKind::RT | PropertyKind::CCS => {
                for (p, v) in out.iter_mut().zip(output.flatten_all()?.to_vec1::<f32>()?) {
                    let v = Some(self.denormalize(v));
                    if self.kind == PropertyKind::RT {
                        p.retention_time = v;
                    } else {
                        p.ccs = v;
                    }
                }
            }
            PropertyKind::MS2 => {
                for (p, rows) in out.iter_mut().zip(self.ms2(&output)?) {
                    p.ms2_intensities = Some(rows);
                }
            }
        }
        Ok(out)
    }

    /// Zero-padded batch input. Charges, NCEs and (if `gate_instruments`)
    /// instruments are only encoded when every peptide in the batch has one.
    fn encode(&self, b: &PeptideBatchData, gate_instruments: bool) -> Result<Tensor> {
        let charges: Option<Vec<i32>> = b.charges.iter().copied().collect();
        let nces: Option<Vec<i32>> = b.nces.iter().copied().collect();
        let all_instruments = b.instruments.iter().all(Option::is_some);
        let instruments = (!gate_instruments || all_instruments).then_some(&b.instruments[..]);
        self.encoder.encode_batch(
            &b.naked_sequence,
            &b.mods,
            &b.mod_sites,
            charges.as_deref(),
            nces.as_deref(),
            instruments,
        )
    }

    /// Training batch: encoded input plus targets (RT, CCS, or MS2 padded to
    /// `[batch][max_len - 1][8]`), as the legacy `prepare_batch_inputs`.
    pub fn batch(&self, peptides: &[PeptideData]) -> Result<PropertyBatch> {
        let b = PeptideBatchData::from(peptides);
        let device = self.encoder.device();
        let scalars = |v: &[Option<f32>]| v.iter().map(|x| x.unwrap_or(0.0)).collect::<Vec<_>>();
        let target = match self.kind {
            PropertyKind::RT => Tensor::new(scalars(&b.retention_times), device)?,
            PropertyKind::CCS => Tensor::new(scalars(&b.ccs), device)?,
            PropertyKind::MS2 => {
                let n = peptides.len();
                anyhow::ensure!(n > 0, "MS2 batch is empty; cannot build target tensor");
                let max_len = b
                    .naked_sequence
                    .iter()
                    .map(|s| s.len().saturating_sub(1))
                    .max();
                let max_len = max_len.unwrap_or(0);
                anyhow::ensure!(
                    max_len > 0,
                    "Could not determine fragment length for MS2 targets"
                );
                let mut targets = vec![0f32; n * max_len * 8];
                for (i, rows) in b.ms2_intensities.iter().enumerate() {
                    let rows = rows.as_ref().ok_or_else(|| {
                        anyhow::anyhow!("Missing MS2 intensities for peptide at index {i}")
                    })?;
                    for (r, row) in rows.iter().take(max_len).enumerate() {
                        let cols = row.len().min(8);
                        let base = (i * max_len + r) * 8;
                        targets[base..base + cols].copy_from_slice(&row[..cols]);
                    }
                }
                Tensor::from_vec(targets, (n, max_len, 8), device)?
            }
        };
        Ok(PropertyBatch {
            input: self.encode(&b, true)?,
            target,
        })
    }

    fn scalar(&self, encoded: &Tensor) -> Result<f32> {
        let values = self
            .forward_t(encoded, false)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        Ok(self.denormalize(values[0]))
    }

    /// Apex-scaled, min-intensity-clamped, denormalized [batch][position][8] MS2 matrices.
    fn ms2(&self, output: &Tensor) -> Result<Vec<Vec<Vec<f32>>>> {
        let processed = crate::models::common::process_ms2_predictions(
            output,
            self.architecture.min_pred_intensity(),
        )?;
        let mut out = processed.to_vec3::<f32>()?;
        out.iter_mut()
            .flatten()
            .flatten()
            .for_each(|v| *v = self.denormalize(*v));
        Ok(out)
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
                ((diff.sqr()? * 0.5)?.mul(&quadratic)? + (abs - 0.5)?.mul(&linear)?)?.mean_all()?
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
                PropertyKind::MS2 => {
                    prediction.ms2 =
                        Some(self.ms2(&self.forward_t(&encoded, false)?)?.swap_remove(0))
                }
            }
            outputs.push(prediction);
        }
        Ok(outputs)
    }
}
