use anyhow::Result;
use candle_core::{DType, Device, IndexOp, Tensor};
use candle_nn::{Dropout, Module, VarBuilder, VarMap};
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use crate::building_blocks::building_blocks::DecoderSmall;
use crate::building_blocks::building_blocks::{
    DecoderHead, DecoderLinear, DecoderMLP, Encoder26aaModChargeCnnTransformerAttnSum,
    MOD_FEATURE_SIZE,
};
use crate::models::common::{create_var_map, load_tensors_from_model};
use crate::utils::peptdeep_utils::{
    load_mod_to_feature_arc, parse_model_constants, ModelConstants,
};
use redeem_nn::device::get_tensor_stats;

// Main Model Struct

#[derive(Clone)]
/// Represents an CNN-TF Collision Cross Section model.
pub struct CCSCNNTFModel {
    varmap: VarMap,
    constants: ModelConstants,
    device: Device,
    mod_to_feature: HashMap<Arc<[u8]>, Vec<f32>>,
    dropout: Dropout,
    ccs_encoder: Encoder26aaModChargeCnnTransformerAttnSum,
    ccs_decoder: DecoderHead,
}

impl CCSCNNTFModel {
    /// Inherent constructor supporting head selection options.
    pub fn new_untrained_with_options(
        device: Device,
        head_type: &str,
        head_learnable_scaler: bool,
    ) -> Result<Self> {
        let varmap = VarMap::new();
        let varbuilder = VarBuilder::from_varmap(&varmap, DType::F32, &device);

        log::trace!("[CCSCNNTFModel] Initializing ccs_encoder");
        let ccs_encoder = Encoder26aaModChargeCnnTransformerAttnSum::new(
            &varbuilder.pp("ccs_encoder"),
            8,   // mod_hidden_dim
            128, // hidden_dim
            256, // ff_dim
            4,   // num_heads
            2,   // num_layers
            100, // max_len
            0.1, // dropout_prob
            &device,
        )?;

        log::trace!("[CCSCNNTFModel] Initializing ccs_decoder (selected head for training)");
        let ccs_decoder = match head_type {
            "small" => DecoderHead::Small(DecoderSmall::new(
                129,
                1,
                &varbuilder.pp("ccs_decoder"),
                head_learnable_scaler,
            )?),
            "linear" => {
                DecoderHead::Linear(DecoderLinear::new(129, 1, &varbuilder.pp("ccs_decoder"))?)
            }
            _ => DecoderHead::MLP(DecoderMLP::new(129, 1, &varbuilder.pp("ccs_decoder"))?),
        };

        let constants = ModelConstants::default();
        let mod_to_feature = load_mod_to_feature_arc(&constants)?;

        Ok(Self {
            varmap,
            constants,
            device,
            mod_to_feature,
            dropout: Dropout::new(0.1),
            ccs_encoder,
            ccs_decoder,
        })
    }
}

// Automatically implement Send and Sync if all fields are Send and Sync
unsafe impl Send for CCSCNNTFModel {}
unsafe impl Sync for CCSCNNTFModel {}

// Core Model Implementation

impl CCSCNNTFModel {
    fn forward_t(&self, xs: &Tensor, train: bool) -> Result<Tensor, candle_core::Error> {
        let (_batch_size, _seq_len, _) = xs.shape().dims3()?;
        let start_mod_x = 1;
        let start_charge = start_mod_x + MOD_FEATURE_SIZE;
        let aa_indices_out = xs.i((.., .., 0))?;
        let (mean, min, max) = get_tensor_stats(&aa_indices_out)?;
        log::debug!("[CCSCNNTFModel] aa_indices_out stats - min: {min}, max: {max}, mean: {mean}");
        let mod_x_out = xs.i((.., .., start_mod_x..start_mod_x + MOD_FEATURE_SIZE))?;
        let charge_out = xs
            .i((.., 0..1, start_charge..start_charge + 1))?
            .squeeze(2)?;
        let x = self
            .ccs_encoder
            .forward(&aa_indices_out, &mod_x_out, &charge_out)?;
        let x = self.dropout.forward(&x, train)?;
        let x = Tensor::cat(&[x, charge_out], 1)?;
        self.ccs_decoder.forward(&x)?.squeeze(1)
    }
}

impl CCSCNNTFModel {
    /// Create a new CCSCNNTFModel from the given model and constants files.
    pub fn new<P: AsRef<Path>>(
        model_path: P,
        constants_path: Option<P>,
        _fixed_sequence_len: usize,
        _num_frag_types: usize,
        _num_modloss_types: usize,
        _mask_modloss: bool,
        device: Device,
    ) -> Result<Self> {
        let tensor_data = load_tensors_from_model(model_path.as_ref(), &device)?;
        let mut varmap = candle_nn::VarMap::new();
        create_var_map(&mut varmap, tensor_data, &device)?;
        let var_store = candle_nn::VarBuilder::from_varmap(&varmap, DType::F32, &device);

        let constants = match constants_path {
            Some(path) => parse_model_constants(path.as_ref().to_str().unwrap())?,
            None => ModelConstants::default(),
        };

        let mod_to_feature = load_mod_to_feature_arc(&constants)?;
        let dropout = Dropout::new(0.1);

        // Use a scoped view of the varstore for the encoder so that
        // internal keys resolve relative to the encoder scope. This
        // avoids accidental key-scope mismatches (root vs scoped names)
        // that can lead to tensors being read as zeros when the
        // top-level VarBuilder is used directly.
        let ccs_encoder = Encoder26aaModChargeCnnTransformerAttnSum::from_varstore(
            &var_store.pp("ccs_encoder"),
            8,   // mod_hidden_dim
            128, // hidden_dim
            256, // ff_dim
            4,   // num_heads
            2,   // num_layers
            100, // max_len (set appropriately for your sequence length)
            0.1, // dropout_prob
            // names are now relative to the `ccs_encoder` scope
            vec!["mod_nn.nn.weight"],
            vec![
                "input_cnn.cnn_short.weight",
                "input_cnn.cnn_medium.weight",
                "input_cnn.cnn_long.weight",
            ],
            vec![
                "input_cnn.cnn_short.bias",
                "input_cnn.cnn_medium.bias",
                "input_cnn.cnn_long.bias",
            ],
            // transformer prefix is local within the ccs_encoder scope
            "input_transformer",
            vec!["attn_sum.attn.0.weight"],
            &device,
        )?;

        // Detect decoder head layout in varstore and load the appropriate head.
        let ccs_decoder = if var_store.get((4, 129), "ccs_decoder.nn.0.weight").is_ok() {
            // Use a scoped view of the var_store for the decoder so relative
            // names like "nn.0.weight" resolve correctly within the
            // `ccs_decoder` prefix. Using the root var_store here previously
            // caused the decoder submodules to fall back to zeros when keys
            // were looked up as local names.
            DecoderHead::Small(DecoderSmall::from_varstore(
                &var_store.pp("ccs_decoder"),
                129,
                1,
                vec![
                    "ccs_decoder.nn.0.weight",
                    "ccs_decoder.nn.1.weight",
                    "ccs_decoder.nn.2.weight",
                ],
                vec!["ccs_decoder.nn.0.bias", "ccs_decoder.nn.2.bias"],
            )?)
        } else if var_store.get((64, 129), "ccs_decoder.nn.0.weight").is_ok() {
            if var_store.get((16, 64), "ccs_decoder.nn.2.weight").is_ok() {
                DecoderHead::MLP(DecoderMLP::from_varstore(
                    &var_store.pp("ccs_decoder"),
                    129,
                    1,
                    vec![
                        "ccs_decoder.nn.0.weight",
                        "ccs_decoder.nn.1.weight",
                        "ccs_decoder.nn.2.weight",
                    ],
                    vec!["ccs_decoder.nn.0.bias", "ccs_decoder.nn.2.bias"],
                )?)
            } else {
                DecoderHead::Linear(DecoderLinear::from_varstore(
                    &var_store.pp("ccs_decoder"),
                    129,
                    1,
                    vec![
                        "ccs_decoder.nn.0.weight",
                        "ccs_decoder.nn.1.weight",
                        "ccs_decoder.nn.2.weight",
                    ],
                    vec!["ccs_decoder.nn.0.bias", "ccs_decoder.nn.2.bias"],
                )?)
            }
        } else {
            return Err(anyhow::anyhow!(
                "Unrecognized decoder layout in model varstore"
            ));
        };

        // Ensure nested encoder transformer is in eval mode when constructed
        // from a pretrained varstore so dropout and training-only layers
        // are disabled by default (prevents subtle mismatches).
        let mut model = Self {
            varmap,
            constants,
            device,
            mod_to_feature,
            dropout,
            ccs_encoder,
            ccs_decoder,
        };
        model.ccs_encoder.set_training(false);
        Ok(model)
    }
}

impl crate::models::architecture::Architecture for CCSCNNTFModel {
    fn forward_t(&self, input: &Tensor, train: bool) -> candle_core::Result<Tensor> {
        CCSCNNTFModel::forward_t(self, input, train)
    }

    fn varmap(&self) -> &VarMap {
        &self.varmap
    }

    fn architecture_name(&self) -> &'static str {
        "ccs_cnn_tf"
    }
}
