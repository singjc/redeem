# Andes parity goldens

Generated from andes commit `cadc3172` using the writable standalone workspace at `/home/singjc/.jcode/scratch/andes-build`, without `.cargo/config.toml` and therefore without `target-cpu=sandybridge`.

Cases:

- `svm_train`: `--seed 42 --results-psms result.target.psms --decoy-results-psms result.decoy.psms --weights result.weights --only-psms -Y --num-threads 2 svm_ref.pin`
- `svm_train_tdc`: same training argv and `svm_ref.pin`
- `folds_train`: same training argv and `folds_ref.pin`
- `collision_train`: same training argv and `fold_collision.pin`
- `svm_static_mixmax`: `--seed 42 --results-psms result.target.psms --decoy-results-psms result.decoy.psms --only-psms --static --override --init-weights svm_ref_perc.weights --num-threads 2 svm_ref.pin`
- `svm_static_tdc`: same static argv plus `-Y`

Regenerate from the repository root:

```sh
BIN=/home/singjc/.jcode/scratch/andes-build/target/debug/examples/run
ROOT=$PWD/redeem-scoring/tests/data
# Run $BIN with each argv above, using absolute paths under ROOT/golden/<case>/.
```

The runner uses `MemLimit { bytes: 1 << 30, sizing: Fixed }`. Outputs are compared byte-for-byte by `tests/golden.rs`.
