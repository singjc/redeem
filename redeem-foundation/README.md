# redeem-foundation

Joint peptide foundation model for ReDeeM. One checkpoint predicts retention time, CCS
and MS2 fragment intensities from a chemistry-aware peptide graph. It also holds a
spectrum-conditioned inverse (causal) decoder that scores and generates peptides for an
observed spectrum, and a fragment-geometry identifier.

## Contents

| Area | Key items |
|------|-----------|
| Runtime (`runtime`) | `Model` (`load`, `predict_records`, `infer_records`, `generate_peptide`, `inverse_mean_nll`), `ModelConfig`, `CheckpointMetadata`, `read_foundation_checkpoint_metadata` |
| Forward network (`model`, `layers`, `config`) | `PeptideFoundationEncoder`, `PeptideFoundationMultiTaskModel`, `PrecursorContextBatch`, `Config` |
| Featurization (`featurize`) | re-exports `PeptideGraphFeaturizer`, `Peptidoform`, `FoundationBatch` from `redeem-foundation-featurizer` |
| Data (`dataset`, `corpus`, `data`, `collate`, `split`, `msp`) | `Dataset`, `DatasetLoader`, `load_foundation_corpus`, `TrainingRecord`, `Collator`, `SplitConfig` |
| Training (`training`, `loss`, `distill`) | `train_foundation_model`, `TrainingConfig`, `TrainingSummary`, `multi_task_loss`, teacher-to-student distillation |
| Inverse decoding (`diffusion`, `causal`, `spectrum`) | `DiffusionConfig`, `DiffusionVocabulary`, `SpectrumEncoder`, `SpectrumConditionedDiffusionBlock`, `PeptideSpectrumCausalModel`, `Spectrum`, `SpectrumCollator` |
| Identification (`identifier_core`, `identifier_api`, `identifier_batch`, `fragment_likelihood`) | `IdentifierService`, `IdentifierBatchService`, `fragment_likelihood_score` |
| Export contract (`export`) | `ExportManifest`, `prepare_foundation_forward_export`, `Model::export_manifest`. The ONNX lowering itself lives in [`redeem-foundation-onnx`](../redeem-foundation-onnx/) |

Architecture and training notes are in [`docs/foundation_model.md`](docs/foundation_model.md).
Runnable entry points live in `examples/` (`foundation_batch_predict`, `foundation_distill`,
`foundation_identify_stream`, ...). ONNX export: `cargo run -p redeem-foundation-onnx --example
foundation_export_onnx -- <checkpoint_dir> <out_dir>`.

### `diffusion.rs` here vs `redeem-dquartic`

`src/diffusion.rs` keeps only the parts shared with the inverse decoder: the residue/PTM
token vocabulary (`DiffusionVocabulary`, `DIFFUSION_*` token ids), `DiffusionConfig`,
`SpectrumEncoder` and `SpectrumConditionedDiffusionBlock`. `causal.rs` builds
`PeptideSpectrumCausalModel` from them, and `Model` stores that decoder under the
`inverse` prefix. The denoising diffusion model itself (collator, reverse sampling,
losses) lives in `redeem-dquartic`.

## Features

- `cuda`: CUDA for Candle and `redeem-nn`.

## Usage

```rust,ignore
use candle_core::Device;
use redeem_core::{PredictionInput, PredictionModel};
use redeem_foundation::{train_foundation_model, Model, TrainingConfig};

// Inference from a checkpoint directory (metadata.yaml + model.safetensors).
let model = Model::load("checkpoints/foundation", Device::Cpu)?;
let mut input = PredictionInput::unmodified("PEPTIDEK");
input.charge = Some(2);
input.nce = Some(25.0);
input.instrument_name = Some("timsTOF".into());
let outputs = model.predict_batch(&[input])?;
println!("rt={:?} ccs={:?}", outputs[0].rt, outputs[0].ccs);

// Training from a prepared run YAML (corpus config + benchmark manifest) into a fresh
// output directory. examples/foundation_training.example.yaml shows a TrainingConfig.
let summary = train_foundation_model(
    "prepared_run.yaml",
    "runs/foundation",
    TrainingConfig::default(),
    None, // optional initial checkpoint
    Device::Cpu,
)?;
println!("checkpoint: {}", summary.checkpoint.display());
```

If `charge` is `None`, CCS and MS2 are returned as `None` and only RT is predicted.

## Related crates

- `redeem-core`: `PredictionInput`/`PredictionOutput` and the `PredictionModel` trait.
- `redeem-nn`: layers and the checkpointable `AdamW` used by the training loop.
- `redeem-foundation-featurizer`: the single implementation of graph featurization.
- `redeem-onnx`: optional ONNX export primitives.
- `redeem-dquartic`: diffusion de novo model built on `diffusion.rs`.
- `redeem-properties` re-exports this crate. `redeem-cli` uses it for foundation
  training and inference, and `redeem identify` runs the `foundation_identify_stream`
  example binary.
