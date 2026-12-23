# redeem-properties

Peptide property prediction for mass spectrometry: retention time (RT), collision cross
section (CCS) and MS2 fragment intensities, in pure Rust on
[candle](https://github.com/huggingface/candle).

This is the published umbrella crate. It re-exports `redeem-peptdeep` at its root (so
`redeem_properties::models`, `pretrained` and `utils` are the peptdeep modules), plus
`redeem_properties::core` (`redeem-core`) and `redeem_properties::foundation`
(`redeem-foundation`).

## Installation

```toml
[dependencies]
redeem-properties = "0.1"
# or the development version
redeem-properties = { git = "https://github.com/singjc/redeem.git", branch = "develop" }
```

### Feature flags

| Feature | Description |
|---------|-------------|
| `legacy-peptdeep-models` (default) | AlphaPeptDeep CNN-LSTM RT/CCS architectures |
| `pretrained-download` (default) | `utils::peptdeep_utils::download_pretrained_models_exist` downloads the pretrained archive |
| `embed-pretrained` | Embed pretrained weights in the binary (source builds with model files on disk) |
| `cuda` | CUDA for the peptdeep and foundation models |
| `onnx-export` | ONNX export of the foundation model |

## Quick start

```rust,ignore
use candle_core::Device;
use redeem_properties::core::PredictionInput;
use redeem_properties::models::property_model::{PropertyKind, PropertyModel};
use redeem_properties::pretrained::{load_pretrained_model, PretrainedModel};

// Pretrained RT model, found on disk with `locate_pretrained_model`.
let rt = load_pretrained_model(PretrainedModel::RedeemRtCnnTf, Device::Cpu)?;

// Custom checkpoint (.safetensors or AlphaPeptDeep .pth) with optional constants YAML.
let ms2 = PropertyModel::load(
    PropertyKind::MS2,
    "path/to/ms2.pth".as_ref(),
    None,
    "ms2_bert",
    Device::Cpu,
)?;

let mut input = PredictionInput::unmodified("AGHCEWQMKYR");
input.charge = Some(2);
input.nce = Some(25.0);
input.instrument_name = Some("QE".into());

let rt_out = rt.predict(&[input.clone()])?;
let ms2_out = ms2.predict(&[input])?;
println!("rt={:?}", rt_out[0].rt);
println!("ms2 rows={}", ms2_out[0].ms2.as_ref().map_or(0, |m| m.len()));
```

`PropertyModel::predict` takes `redeem_core::PredictionInput` and returns
`PredictionOutput` (`rt`, `ccs`, `ms2`). For training, `PropertyModel` implements
`redeem_nn::trainer::Trainable`. See the
[`redeem-peptdeep` README](../redeem-peptdeep/README.md) for a fine-tuning example.

## Architectures

| Property | Architecture | Identifier | Struct |
|----------|--------------|------------|--------|
| RT | CNN-LSTM | `rt_cnn_lstm` | `RTCNNLSTMModel` |
| RT | CNN-Transformer | `rt_cnn_tf` | `RTCNNTFModel` |
| CCS | CNN-LSTM | `ccs_cnn_lstm` | `CCSCNNLSTMModel` |
| CCS | CNN-Transformer | `ccs_cnn_tf` | `CCSCNNTFModel` |
| MS2 | BERT | `ms2_bert` | `MS2BertModel` |

## Pretrained models

| `PretrainedModel` | Architecture | Property |
|-------------------|--------------|----------|
| `AlphapeptdeepRtCnnLstm` | CNN-LSTM | RT |
| `AlphapeptdeepCcsCnnLstm` | CNN-LSTM | CCS |
| `AlphapeptdeepMs2Bert` | BERT | MS2 |
| `RedeemRtCnnTf` | CNN-Transformer | RT |
| `RedeemCcsCnnTf` | CNN-Transformer | CCS |

`locate_pretrained_model` searches, in order:

1. `$REDEEM_PRETRAINED_MODELS_DIR/<path>`
2. the user data directory (`default_pretrained_models_dir()`)
3. `$CARGO_MANIFEST_DIR/data/pretrained_models/<path>`
4. `./data/pretrained_models/<path>`

`utils::peptdeep_utils::download_pretrained_models_exist()` (feature
`pretrained-download`) downloads and unpacks the models into the first or second location.

## Python bindings

[`redeem-properties-py`](../redeem-properties-py) wraps this library with PyO3:

```python
import redeem_properties

model = redeem_properties.RTModel.from_pretrained("rt")
rt_values = model.predict(["PEPTIDE", "SEQU[+42.0106]ENCE"])
```

## License

See the repository [LICENSE](../LICENSE) file.
