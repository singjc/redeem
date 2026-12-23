# redeem-peptdeep

AlphaPeptDeep-compatible peptide property models for ReDeeM: retention time (RT),
collision cross section (CCS) and MS2 fragment intensities, built on Candle. It loads
AlphaPeptDeep `.pth` checkpoints and ReDeeM `.safetensors` checkpoints.

## Contents

| Module | Key items |
|--------|-----------|
| `models::property_model` | `PropertyModel` (`load`, `new`, `predict`, `predict_peptides`, `inference_peptides`, `batch`), `PropertyKind` (`RT`, `CCS`, `MS2`), `PropertyBatch` |
| `models::architecture` | `Architecture` trait (`forward_t`, `varmap`, `architecture_name`) |
| `models::*_model` | `RTCNNLSTMModel`, `RTCNNTFModel`, `CCSCNNLSTMModel`, `CCSCNNTFModel`, `MS2BertModel` |
| `models::peptide_encoder` | `PeptideEncoder` (sequence, modification, charge, NCE and instrument encoding) |
| `pretrained` | `PretrainedModel`, `load_pretrained_model`, `locate_pretrained_model`, `cache_pretrained_model` |
| `utils` | `data_handling::PeptideData`, `peptdeep_utils::load_modifications`, `mz_utils::compute_precursor_mz`, `stats` |
| `building_blocks` | input encoders (`Input26aaModPositionalEncoding`, `Encoder26aaModCnnLstmAttnSum`, ...), `SeqTransformer`, `DecoderLinear`, `DecoderMLP` |

`PropertyModel` wraps one `Architecture` with its `PeptideEncoder`, `PropertyKind` and
target normalization. It implements `redeem_core::PredictionModel` for inference and
`redeem_nn::trainer::Trainable` for training. `PropertyModel::load` accepts the
architecture names `rt_cnn_lstm`, `rt_cnn_tf`, `ccs_cnn_lstm`, `ccs_cnn_tf` and `ms2_bert`.

## Features

- `legacy-peptdeep-models` (default): the AlphaPeptDeep CNN-LSTM RT/CCS architectures.
- `pretrained-download` (default): `utils::peptdeep_utils::download_pretrained_models_exist`
  downloads and unpacks the pretrained archive into `REDEEM_PRETRAINED_MODELS_DIR` or
  `default_pretrained_models_dir()`.
- `embed-pretrained`: embed `assets/pretrained_models` in the binary.
- `cuda`: CUDA for Candle and `redeem-nn`.

`locate_pretrained_model` searches `REDEEM_PRETRAINED_MODELS_DIR`, then
`default_pretrained_models_dir()`, then `data/pretrained_models/` under
`$CARGO_MANIFEST_DIR` and the working directory.

## Inference

```rust,ignore
use candle_core::Device;
use redeem_core::PredictionInput;
use redeem_peptdeep::models::property_model::{PropertyKind, PropertyModel};
use redeem_peptdeep::pretrained::{load_pretrained_model, locate_pretrained_model, PretrainedModel};

// Pretrained model by name ...
let rt = load_pretrained_model(PretrainedModel::RedeemRtCnnTf, Device::Cpu)?;
// ... or any checkpoint with an explicit kind and architecture.
let path = locate_pretrained_model(PretrainedModel::RedeemCcsCnnTf)?;
let ccs = PropertyModel::load(PropertyKind::CCS, &path, None, "ccs_cnn_tf", Device::Cpu)?;

let mut input = PredictionInput::unmodified("PEPTIDEK");
input.charge = Some(2);
println!("rt={:?}", rt.predict(&[input.clone()])?[0].rt);
println!("ccs={:?}", ccs.predict(&[input])?[0].ccs);
```

## Training

```rust,ignore
use candle_core::Device;
use redeem_nn::trainer::{train, TrainConfig, Trainable};
use redeem_peptdeep::models::property_model::PropertyBatch;
use redeem_peptdeep::pretrained::{load_pretrained_model, PretrainedModel};
use redeem_peptdeep::utils::data_handling::PeptideData;

let model = load_pretrained_model(PretrainedModel::RedeemRtCnnTf, Device::Cpu)?;
let peptide = |seq: &str, rt: f32| {
    PeptideData::new(seq, seq, "", "", None, None, None, None, Some(rt), None, None, None)
};
let peptides = vec![peptide("PEPTIDEK", 0.31), peptide("AGHCEWQMKYR", 0.42)];
let batches: Vec<PropertyBatch> = peptides.chunks(64).map(|c| model.batch(c)).collect::<Result<_, _>>()?;

let config = TrainConfig {
    learning_rate: 1e-4,
    epochs: 2,
    early_stopping_patience: 5,
    warmup_fraction: None,
    checkpoint_dir: None,
    checkpoint_prefix: "redeem_rt_cnn_tf".into(),
    trainable_prefixes: None,
};
let report = train(&model, &config, move |_| batches.clone(), None::<fn(usize) -> Vec<PropertyBatch>>)?;
model.varmap().save("rt_finetuned.safetensors")?;
```

`batch` uses the `PeptideData` targets as given, so they must already be in the model's
normalized target space. `redeem properties train` in `redeem-cli` runs this flow from a
YAML config: it normalizes targets while loading data and stores the factors in the
checkpoint with `models::common::write_output_normalization_to_varmap`.

## Related crates

- `redeem-core`: `PredictionInput`, `PredictionOutput`, `PredictionModel`.
- `redeem-nn`: layers, BiLSTM, transformer encoder, schedules and the `trainer` loop.
- `redeem-properties` re-exports this crate. `redeem-cli` uses it for prediction and
  training, `redeem-properties-py` for prediction.
