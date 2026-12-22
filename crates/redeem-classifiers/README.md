# redeem-classifiers

Semi-supervised PSM rescoring in the style of Percolator: a linear SVM
([`light-svm`](https://crates.io/crates/light-svm)) is trained iteratively on
confident targets vs decoys with cross-validation folds, and PSMs are ranked by
the per-fold calibrated score. q-values come from target-decoy competition
(`stats::tdc`, ties handled as blocks).

- Deterministic: every fold uses a seeded RNG.
- Features are standardized by default.
- No plotting or file-format code: reading `.pin` files lives in `redeem-io`,
  reports live in `redeem-cli`.

## Usage

```rust
use redeem_classifiers::config::ModelConfig;
use redeem_classifiers::data_handling::RankGrouping;
use redeem_classifiers::psm_scorer::SemiSupervisedLearner;

let mut learner = SemiSupervisedLearner::new(
    ModelConfig::default(),   // linear SVM, C+ = C- = 1
    0.01,                     // train FDR
    3,                        // cross-validation folds
    10,                       // max iterations
    None,                     // class sampling percentages
    true,                     // scale features
    false,                    // normalize scores
    RankGrouping::Percolator,
    42,                       // seed
);
let (scores, ranks) = learner.fit(x, labels, metadata)?;
```

See `examples/svm_semi_supervised_learning.rs` for a runnable version, or use
the CLI: `redeem classifiers score input.pin --output scored.tsv`.
