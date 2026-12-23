use crate::properties::{load_data::load_peptide_data, train::input::PropertyTrainConfig};
use anyhow::{Context, Result};
use candle_core::{DType, Tensor};
use redeem_nn::{
    device::get_device,
    trainer::{TrainConfig, Trainable, train},
};
use redeem_peptdeep::models::{
    architecture::Architecture,
    ccs_cnn_lstm_model::CCSCNNLSTMModel,
    ccs_cnn_tf_model::CCSCNNTFModel,
    model_interface::ModelInterface,
    ms2_bert_model::MS2BertModel,
    peptide_encoder::PeptideEncoder,
    property_model::{PropertyBatch, PropertyKind, PropertyModel},
    rt_cnn_lstm_model::RTCNNLSTMModel,
    rt_cnn_transformer_model::RTCNNTFModel,
};
use redeem_peptdeep::utils::{
    data_handling::{PeptideData, TargetNormalization},
    peptdeep_utils::load_modifications,
};

fn wrap<A: ModelInterface + Architecture + Send + Sync + 'static>(
    model: A,
    device: &candle_core::Device,
    kind: PropertyKind,
    norm: TargetNormalization,
) -> PropertyModel {
    let encoder = PeptideEncoder::new(
        device.clone(),
        model.get_mod_element_count(),
        model.get_mod_to_feature().clone(),
    );
    PropertyModel::new(Box::new(model), encoder, kind, norm)
}

fn target(
    kind: PropertyKind,
    peptides: &[PeptideData],
    device: &candle_core::Device,
) -> Result<Tensor> {
    match kind {
        PropertyKind::RT => Ok(Tensor::from_vec(
            peptides
                .iter()
                .map(|p| p.retention_time.unwrap_or_default())
                .collect(),
            peptides.len(),
            device,
        )?
        .to_dtype(DType::F32)?),
        PropertyKind::CCS => Ok(Tensor::from_vec(
            peptides.iter().map(|p| p.ccs.unwrap_or_default()).collect(),
            peptides.len(),
            device,
        )?
        .to_dtype(DType::F32)?),
        PropertyKind::MS2 => Ok(Tensor::from_vec(
            peptides
                .iter()
                .map(|p| {
                    p.ms2_intensities
                        .as_ref()
                        .and_then(|x| x.first())
                        .and_then(|x| x.first())
                        .copied()
                        .unwrap_or_default()
                })
                .collect(),
            peptides.len(),
            device,
        )?
        .to_dtype(DType::F32)?),
    }
}

fn batches(
    model: &PropertyModel,
    peptides: &[PeptideData],
    batch_size: usize,
    kind: PropertyKind,
    device: &candle_core::Device,
) -> Result<Vec<PropertyBatch>> {
    peptides
        .chunks(batch_size.max(1))
        .map(|chunk| {
            let sequences = chunk
                .iter()
                .map(|p| p.naked_sequence.clone())
                .collect::<Vec<_>>();
            let mods = chunk.iter().map(|p| p.mods.clone()).collect::<Vec<_>>();
            let sites = chunk
                .iter()
                .map(|p| p.mod_sites.clone())
                .collect::<Vec<_>>();
            let charges = chunk.iter().map(|p| p.charge).collect::<Vec<_>>();
            let nces = chunk.iter().map(|p| p.nce).collect::<Vec<_>>();
            let instruments = chunk
                .iter()
                .map(|p| p.instrument.clone())
                .collect::<Vec<_>>();
            Ok(PropertyBatch {
                input: model.encoder().encode_batch(
                    &sequences,
                    &mods,
                    &sites,
                    Some(
                        &charges
                            .iter()
                            .map(|v| v.unwrap_or_default())
                            .collect::<Vec<_>>(),
                    ),
                    Some(
                        &nces
                            .iter()
                            .map(|v| v.unwrap_or_default())
                            .collect::<Vec<_>>(),
                    ),
                    Some(&instruments),
                )?,
                target: target(kind, chunk, device)?,
            })
        })
        .collect()
}

pub fn run_training(config: &PropertyTrainConfig) -> Result<()> {
    if config.model_arch == "foundation" {
        return crate::properties::foundation::run_training(config);
    }
    let modifications = load_modifications().context("Failed to load modifications")?;
    let (train_peptides, norm) = load_peptide_data(
        &config.train_data,
        &config.model_arch,
        Some(config.nce),
        Some(config.instrument.clone()),
        Some(config.normalization.clone().unwrap()),
        None,
        true,
        &modifications,
    )?;
    let val_peptides = config
        .validation_data
        .as_ref()
        .map(|path| {
            load_peptide_data(
                path,
                &config.model_arch,
                Some(config.nce),
                Some(config.instrument.clone()),
                Some(config.normalization.clone().unwrap()),
                Some(norm),
                true,
                &modifications,
            )
            .map(|x| x.0)
        })
        .transpose()?;
    let device = get_device(&config.device)?;
    let kind = if config.model_arch.contains("ms2") {
        PropertyKind::MS2
    } else if config.model_arch.contains("ccs") {
        PropertyKind::CCS
    } else {
        PropertyKind::RT
    };
    let model = match (&config.checkpoint_file, config.model_arch.as_str()) {
        (Some(path), "rt_cnn_lstm") => wrap(
            RTCNNLSTMModel::new(path, None, 0, 8, 4, true, device.clone())?,
            &device,
            kind,
            norm,
        ),
        (Some(path), "rt_cnn_tf") => wrap(
            RTCNNTFModel::new(path, None, 0, 8, 4, true, device.clone())?,
            &device,
            kind,
            norm,
        ),
        (Some(path), "ccs_cnn_lstm") => wrap(
            CCSCNNLSTMModel::new(path, None, 0, 8, 4, true, device.clone())?,
            &device,
            kind,
            norm,
        ),
        (Some(path), "ccs_cnn_tf") => wrap(
            CCSCNNTFModel::new(path, None, 0, 8, 4, true, device.clone())?,
            &device,
            kind,
            norm,
        ),
        (Some(path), "ms2_bert") => wrap(
            MS2BertModel::new(path, None, 0, 8, 4, true, device.clone())?,
            &device,
            kind,
            norm,
        ),
        (None, "rt_cnn_lstm") => wrap(
            RTCNNLSTMModel::new_untrained(device.clone())?,
            &device,
            kind,
            norm,
        ),
        (None, "rt_cnn_tf") => wrap(
            RTCNNTFModel::new_untrained_with_options(
                device.clone(),
                &config.head_type,
                config.head_learnable_scaler,
            )?,
            &device,
            kind,
            norm,
        ),
        (None, "ccs_cnn_lstm") => wrap(
            CCSCNNLSTMModel::new_untrained(device.clone())?,
            &device,
            kind,
            norm,
        ),
        (None, "ccs_cnn_tf") => wrap(
            CCSCNNTFModel::new_untrained_with_options(
                device.clone(),
                &config.head_type,
                config.head_learnable_scaler,
            )?,
            &device,
            kind,
            norm,
        ),
        (None, "ms2_bert") => wrap(
            MS2BertModel::new_untrained(device.clone())?,
            &device,
            kind,
            norm,
        ),
        _ => anyhow::bail!("Unsupported model architecture: {}", config.model_arch),
    };
    let batch_size = config.batch_size;
    let val_batch_size = config.validation_batch_size.unwrap_or(batch_size);
    let train_config = TrainConfig {
        learning_rate: config.learning_rate as f64,
        epochs: config.epochs,
        early_stopping_patience: config.early_stopping_patience,
        warmup_fraction: config.warmup_fraction.map(|v| v as f64),
        checkpoint_dir: std::path::Path::new(&config.output_file)
            .parent()
            .map(|p| p.to_path_buf()),
        checkpoint_prefix: std::path::Path::new(&config.output_file)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("model")
            .to_string(),
    };
    let train_batches = batches(&model, &train_peptides, batch_size, kind, &device)?;
    let val_batches = val_peptides
        .as_ref()
        .map(|data| batches(&model, data, val_batch_size, kind, &device))
        .transpose()?;
    train(
        &model,
        &train_config,
        move |_| train_batches.clone(),
        val_batches.map(|batches| move |_| batches.clone()),
    )?;
    model.varmap().save(&config.output_file)?;
    Ok(())
}
