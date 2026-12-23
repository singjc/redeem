# redeem-foundation-onnx

ONNX export for trained `redeem-foundation` checkpoints: one graph that returns RT, CCS and
MS2 together, with embedded weights. It is a separate crate because it depends on the git-only
`candle-onnx-export` fork (through `redeem-onnx`); keeping it out of `redeem-foundation` lets
that crate and `redeem-properties` publish to crates.io. This crate is `publish = false`.

## Contents

- `save_forward_onnx_from_weights`, `export_forward_onnx_from_weights`,
  `export_forward_onnx_with_tensors`, `export_forward_onnx`: model-level entry points taking a
  loaded `redeem_foundation::Model`.
- `encoder_export_boundary`, `emit_encoder_onnx`: encoder boundary checks (the encoder lowering
  itself fails closed until it is implemented).
- Graph builders per block (`build_foundation_*_graph`), `TensorTable` (checkpoint tensors in
  exporter namespaces), `ExportContext`, `ExportInitializers` and the `ModelExport` trait.

## Usage

```bash
cargo run --release -p redeem-foundation-onnx --example foundation_export_onnx -- \
    <checkpoint_dir> <out_dir>
```

Writes `model.onnx`, `manifest.json` (input/output contract and RT/CCS de-normalization) and
`instrument_contexts.tsv`. `scripts/foundation_onnx/` packages and validates releases.

```rust,ignore
use candle_core::Device;
use redeem_foundation::Model;

let model = Model::load("checkpoint_dir", Device::Cpu)?;
let manifest = model.export_manifest()?;
redeem_foundation_onnx::save_forward_onnx_from_weights(&model, "out/model.onnx")?;
```

## Tests

`cargo test -p redeem-foundation-onnx` includes `forward_export_bytes_are_stable`, which pins
the serialized graph of a deterministic model. Update its constant only for an intentional
graph change.
