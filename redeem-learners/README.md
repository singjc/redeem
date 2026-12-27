# redeem-learners

Pluggable PSM rescoring models for [`redeem-scoring`](../redeem-scoring). Each model
implements `redeem_scoring::Learner`, so the engine's cross-fitted training loop, target-decoy
or Percolator-RESET FDR control, and PEP estimation apply to it unchanged.

| Name | Model |
|---|---|
| `svm` | `redeem_scoring::Svm`, linear L2-SVM with fixed C (`cpos`, `cneg`) |
| `lda` | `redeem_scoring::Lda` |
| `gbdt` | `Gbdt`, histogram gradient-boosted trees (std + rayon), boosted from an SVM margin (`"init": "lda"` for an LDA one) |
| `mlp` | `Mlp`, a multilayer perceptron added to an SVM margin (hand-written backprop on `gemm`, minibatches split across cores; `"base": "none"` for the network alone) |

`rescore_with(&pin, "gbdt", &json!({"trees": 30}), &cfg)` picks a model by name. Its
hyperparameters come from a JSON object, and missing fields take their defaults. `redeem score
--model-type <name>` uses the same registry, with the config's `model` object as the
parameters.

## Adding a model

1. Add a module with a hyperparameter struct (`Default` plus `serde::Deserialize` with
   `#[serde(default, deny_unknown_fields)]`) that implements `Learner`.
2. Add one arm to `rescore_with` and the name to `MODELS`.

`tests/learners.rs` then runs it with and without RESET, and checks that it is
deterministic and finds targets.

## Comparing models

```bash
cargo run --release -p redeem-learners --example bench -- results.pin gbdt \
    --params '{"trees":30}' --iterations 3 --seeds 42,1,2,3 [--reset]
```

This prints the targets at 1% FDR and the wall time for each seed.
