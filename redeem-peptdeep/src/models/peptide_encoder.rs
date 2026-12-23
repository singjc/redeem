use anyhow::Result;
use candle_core::{DType, Device, Tensor};
use rayon::prelude::*;
use std::{collections::HashMap, sync::Arc};

use crate::building_blocks::featurize::{
    aa_indices_tensor_from_arc, get_mod_features_from_parsed_arc,
};
use crate::utils::peptdeep_utils::parse_instrument_index;

const CHARGE_FACTOR: f64 = 0.1;
const NCE_FACTOR: f64 = 0.01;

/// Encodes peptide sequences and optional acquisition context into model inputs.
#[derive(Debug, Clone)]
pub struct PeptideEncoder {
    device: Device,
    mod_feature_size: usize,
    mod_to_feature: HashMap<Arc<[u8]>, Vec<f32>>,
}

impl PeptideEncoder {
    pub fn from_constants(
        device: Device,
        constants: &crate::utils::peptdeep_utils::ModelConstants,
    ) -> Result<Self> {
        let mapping = crate::utils::peptdeep_utils::load_mod_to_feature_arc(constants)?;
        Ok(Self::new(device, constants.mod_elements.len(), mapping))
    }

    pub fn new(
        device: Device,
        mod_feature_size: usize,
        mod_to_feature: HashMap<Arc<[u8]>, Vec<f32>>,
    ) -> Self {
        Self {
            device,
            mod_feature_size,
            mod_to_feature,
        }
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn encode(
        &self,
        sequence: &Arc<[u8]>,
        mods: &Arc<[u8]>,
        mod_sites: &Arc<[u8]>,
        charge: Option<i32>,
        nce: Option<i32>,
        instrument: Option<&Arc<[u8]>>,
    ) -> Result<Tensor> {
        let aa = aa_indices_tensor_from_arc(sequence, &self.device)?;
        let (batch, seq_len, _) = aa.shape().dims3()?;
        let names: Vec<Arc<[u8]>> = std::str::from_utf8(mods)
            .unwrap_or("")
            .split(';')
            .filter(|s| !s.is_empty())
            .map(|s| Arc::from(s.as_bytes().to_vec().into_boxed_slice()))
            .collect();
        let sites: Vec<usize> = std::str::from_utf8(mod_sites)
            .unwrap_or("")
            .split(';')
            .filter(|s| !s.is_empty())
            .map(str::parse)
            .collect::<std::result::Result<_, _>>()?;
        let modification = get_mod_features_from_parsed_arc(
            &names,
            &sites,
            seq_len,
            self.mod_feature_size,
            &self.mod_to_feature,
            &self.device,
        )?;
        let mut features = vec![aa, modification];
        if let Some(value) = charge {
            features.push(
                Tensor::from_slice(
                    &vec![value as f64 * CHARGE_FACTOR; seq_len],
                    &[batch, seq_len, 1],
                    &self.device,
                )?
                .to_dtype(DType::F32)?,
            );
        }
        if let Some(value) = nce {
            features.push(
                Tensor::from_slice(
                    &vec![value as f64 * NCE_FACTOR; seq_len],
                    &[batch, seq_len, 1],
                    &self.device,
                )?
                .to_dtype(DType::F32)?,
            );
        }
        if let Some(value) = instrument {
            let index = parse_instrument_index(std::str::from_utf8(value).unwrap_or("")) as u32;
            features.push(
                Tensor::from_slice(&vec![index; seq_len], &[batch, seq_len, 1], &self.device)?
                    .to_dtype(DType::F32)?,
            );
        }
        if features.len() == 1 {
            Ok(features.remove(0))
        } else {
            Ok(Tensor::cat(&features, 2)?)
        }
    }

    pub fn encode_batch(
        &self,
        sequences: &[Arc<[u8]>],
        mods: &[Arc<[u8]>],
        sites: &[Arc<[u8]>],
        charges: Option<&[i32]>,
        nces: Option<&[i32]>,
        instruments: Option<&[Option<Arc<[u8]>>]>,
    ) -> Result<Tensor> {
        let tensors: Vec<Tensor> = (0..sequences.len())
            .into_par_iter()
            .map(|i| {
                self.encode(
                    &sequences[i],
                    &mods[i],
                    &sites[i],
                    charges.map(|x| x[i]),
                    nces.map(|x| x[i]),
                    instruments.and_then(|x| x[i].as_ref()),
                )
            })
            .collect::<Result<_>>()?;
        if tensors.is_empty() {
            anyhow::bail!("encoding batch of peptides produced no tensors")
        }
        let max_len = tensors
            .iter()
            .map(|x| x.shape().dims3().unwrap().1)
            .max()
            .unwrap();
        let feature_dim = tensors[0].shape().dims3()?.2;
        let padded: Vec<Tensor> = tensors
            .into_par_iter()
            .map(|tensor| {
                let (_, len, dim) = tensor.shape().dims3()?;
                if dim != feature_dim {
                    anyhow::bail!("inconsistent encoded feature dimensions")
                }
                if len < max_len {
                    let pad =
                        Tensor::zeros(&[1, max_len - len, dim], tensor.dtype(), tensor.device())?;
                    Ok(Tensor::cat(&[&tensor, &pad], 1)?)
                } else {
                    Ok(tensor)
                }
            })
            .collect::<Result<_>>()?;
        Ok(Tensor::cat(&padded, 0)?)
    }
}
