# redeem-foundation-featurizer

Slim, model-independent graph featurizer for the ReDeeM foundation model. It turns
peptidoforms into dense residue/atom tensors and contains no model, ONNX, download or
training code, so training, inference and external hosts share one implementation.

## Contents

- `PeptideGraphFeaturizer`: `new(FoundationFeaturizerConfig)`, `featurize` (Candle
  tensors, feature `candle`) and `featurize_data` (plain `Vec` buffers).
- `FoundationFeaturizerConfig`: `max_sequence_len` (64), `max_atoms_per_residue` (24),
  `atom_feature_dim` (12, must equal `redeem_core::chemistry::ATOM_FEATURE_DIM`).
- `FoundationTensorBatch`: row-major `atom_features`, `adjacency`, `atom_mask`,
  `residue_ids`, `residue_mask` plus context buffers. `set_context(&[PrecursorContext])`
  fills charge/m/z/NCE/instrument values and presence flags. `validate` checks shapes.
- `FoundationBatch`: the same graph tensors as Candle `Tensor`s.
- `PrecursorContext`, `FeaturizerError`, `residue_token_id`.
- Re-exports of `redeem-core` peptide and chemistry types (`Peptidoform`, `Modification`,
  `ModificationSite`, `common_unimod_definition`, ...).
- `include/redeem_foundation_v3_layout.hpp`: the same tensor layout for C++ ONNX hosts.
- `fixtures/`: golden tensors checked by `tests/parity_fixture.rs`.

## Features

- `candle` (default): Candle tensor output through `featurize` and `FoundationBatch`.
  Build with `default-features = false` for a dependency-light featurizer that only
  produces `FoundationTensorBatch`.

## Usage

```rust,ignore
use redeem_core::parse_modified_peptide;
use redeem_foundation_featurizer::{
    FoundationFeaturizerConfig, PeptideGraphFeaturizer, PrecursorContext,
};

let featurizer = PeptideGraphFeaturizer::new(FoundationFeaturizerConfig::default())?;
let peptides = vec![parse_modified_peptide("PEPTM[+15.9949]IDEK")?];

let mut batch = featurizer.featurize_data(&peptides)?;
batch.set_context(&[PrecursorContext {
    charge: Some(2),
    nce: Some(25.0),
    ..PrecursorContext::default()
}])?;
batch.validate()?;
assert_eq!(batch.atom_features.len(), 64 * 24 * 12);
```

## Related crates

- `redeem-core`: peptidoform, modification and residue chemistry definitions.
- `redeem-foundation`: re-exports this crate from its `featurize` module and feeds
  `FoundationBatch` to the model.
- ONNX hosts: graphs exported by `redeem-foundation` (through `redeem-onnx`) take the
  `featurize_data` buffers as inputs. The C++ header documents the same layout.
