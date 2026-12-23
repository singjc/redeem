# redeem-scoring

Native target-decoy rescoring for PIN data. The implementation is derived from
andes and Percolator. See `NOTICE` for attribution and licensing.

## Entry points

- `percolate(&Pin, &PercolatorConfig)` is the Percolator-compatible linear SVM
  path. It preserves the native Percolator training, fold, score, q-value, and
  PEP behavior.
- `rescore(&Pin, &Learner, &RescoreConfig)` supports the native LDA and histogram
  gradient-boosted decision tree (`Gbdt`) learners, as well as custom learners.
  It cross-fits the model, then computes target-decoy q-values and posterior
  error probabilities in PIN row order.

Both paths are library APIs and do not require constructing an argument vector.
The `run` function remains as the command-compatible wrapper that parses native
flags and writes Percolator-style target and decoy TSV files.

## Adding a model

Implement `learn::Learner` for the model, then pass it to `rescore`:

```rust,ignore
use redeem_scoring::{rescore, Learner, Pin, RescoreConfig};

struct MyModel;
// impl Learner for MyModel { ... }

let scored = rescore(&pin, &MyModel, &RescoreConfig::default())?;
```

A learner supplies model fitting and scoring. The generic engine owns the
cross-fitted training loop and statistical post-processing, so new models do
not need to duplicate fold handling or q-value/PEP calculation.

## Attribution

The native engine is derived from andes rescore (`cadc3172`) and Percolator
(`a9783ee8`). See `NOTICE` for Apache-2.0 attribution.
