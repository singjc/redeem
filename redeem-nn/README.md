# redeem-nn

Model-agnostic Candle building blocks and training utilities shared by the ReDeeM
architectures. Nothing here knows about peptides or a specific model.

## Contents

| Module | Key items |
|--------|-----------|
| `layers` | `Linear` (fast inference path), `linear`, `linear_no_bias`, `LayerNorm`, `set_fused_layer_norm`, `MultiHeadSelfAttention`, `MultiHeadCrossAttention` |
| `transformer` | `TransformerEncoder`, `TransformerEncoderLayer`, `MultiHeadAttention`, `FeedForward`, `create_sinusoidal_encoding` |
| `lstm` | `Lstm`, `LstmConfig`: multi-layer, optionally bidirectional LSTM with PyTorch weight names |
| `sequential` | `Sequential`, `seq` |
| `optim` | `AdamW` and `AdamWConfig` with SafeTensors-checkpointable moment state |
| `schedule` | `LRScheduler` trait, `CosineWithWarmup` |
| `trainer` | `Trainable` trait, `train`, `TrainConfig`, `TrainReport`, `EpochReport`, `StepReport`, `BatchMetrics` |
| `device` | `get_device("cpu" \| "cuda" \| "cuda:N")`, `device(cpu)` |
| `progress` | `Progress` bar, `get_rss_memory` |
| `summary` | `param_count`, `summary_detailed`, `summary_pretty` for a `VarMap` |

## Features

- `cuda`: enables CUDA in `candle-core` and `candle-nn`.

## Training with `trainer`

A model implements `Trainable` (one scalar loss per batch, plus its `VarMap`) and
`train` runs AdamW with cosine warmup, optional validation early stopping and
optional per-epoch SafeTensors checkpoints.

```rust,ignore
use candle_core::{DType, Device, Module, Tensor};
use candle_nn::{VarBuilder, VarMap};
use redeem_nn::layers::{linear, Linear};
use redeem_nn::trainer::{train, TrainConfig, Trainable};

struct Regressor { varmap: VarMap, head: Linear }
struct Batch { x: Tensor, y: Tensor }

impl Trainable for Regressor {
    type Batch = Batch;
    fn loss(&self, batch: &Batch, _train: bool) -> candle_core::Result<Tensor> {
        self.head.forward(&batch.x)?.sub(&batch.y)?.sqr()?.mean_all()
    }
    fn varmap(&self) -> &VarMap { &self.varmap }
}

let device = Device::Cpu;
let varmap = VarMap::new();
let head = linear(4, 1, VarBuilder::from_varmap(&varmap, DType::F32, &device).pp("head"))?;
let model = Regressor { varmap, head };
let make_batches = |_epoch: usize| -> Vec<Batch> {
    let x = Tensor::randn(0f32, 1.0, (32, 4), &Device::Cpu).unwrap();
    let y = x.sum_keepdim(1).unwrap();
    vec![Batch { x, y }]
};

let config = TrainConfig {
    learning_rate: 1e-2,
    epochs: 5,
    early_stopping_patience: 3,
    warmup_fraction: None, // defaults to 0.12
    checkpoint_dir: None,
    checkpoint_prefix: "regressor".into(),
    trainable_prefixes: None,
};
let report = train(&model, &config, make_batches, Some(make_batches))?;
println!("best epoch: {:?}", report.best_epoch);
```

Override `Trainable::loss_with_metrics` to also report MAE/RMSE/R2/accuracy per batch.

## Related crates

- `redeem-peptdeep`: builds its architectures from `lstm`, `transformer`, `sequential`
  and `schedule`, and `PropertyModel` implements `Trainable`.
- `redeem-cli`: `redeem properties train` selects a device with `get_device` and trains a
  peptdeep `PropertyModel` with `train`.
- `redeem-foundation`: uses `layers` and the checkpointable `AdamW` in its own multi-task
  training loop. `redeem-dquartic` uses `layers::LayerNorm`.
