# redeem-cli

Command-line interface for [ReDeeM](../README.md): peptide property training and
inference, foundation benchmark preparation, spectrum identification and PSM scoring.

The `redeem` binary uses [`redeem-peptdeep`](../redeem-peptdeep/) and
[`redeem-foundation`](../redeem-foundation/) for property models,
[`redeem-scoring`](../redeem-scoring/) for PSM scoring, [`redeem-io`](../redeem-io/) for
library input, and [`redeem-nn`](../redeem-nn/) for device selection and the
peptdeep training loop.

> [!NOTE]
> The CLI is still under development.

## Installation

```bash
cargo install redeem-cli
# from a checkout
cargo install --path .
# with GPU support (requires the CUDA toolkit)
cargo install redeem-cli --features cuda
cargo install --path . --features cuda
```

## Usage

```
redeem <COMMAND>

Commands:
  properties   Train or run peptide property prediction models
  identify     Identify grouped MS2 spectra using the frozen practical identifier
  score        Score Percolator PIN files
```

Configuration files are JSON. `properties train` and `properties inference` print a
JSON template when run without `CONFIG`. `score` falls back to default
settings.

### Properties: train

```bash
redeem properties train [CONFIG] [-d <TRAIN_DATA>] [-v <VALIDATION_DATA>] \
    [-o <OUTPUT_FILE>] [-m <MODEL_ARCH>] [-c <CHECKPOINT_FILE>]
```

| Argument | Description |
|----------|-------------|
| `-d`, `--train_data` | Training data. Peptdeep models take TSV/CSV, `foundation` takes a prepared run YAML |
| `-v`, `--validation_data` | Validation data (peptdeep models only) |
| `-o`, `--output_file` | Output `.safetensors` model (or foundation output directory) |
| `-m`, `--model_arch` | `rt_cnn_lstm`, `rt_cnn_tf`, `ccs_cnn_lstm`, `ccs_cnn_tf`, `ms2_bert` or `foundation` |
| `-c`, `--checkpoint_file` | Initialization checkpoint (a checkpoint directory for `foundation`) |

Peptdeep models are trained as a `PropertyModel` with `redeem_nn::trainer::train`.
`rt_cnn_lstm` and `ccs_cnn_lstm` need a checkpoint. The other architectures can also
start untrained.

```bash
redeem properties train config.json -d train.tsv -v val.tsv -o model.safetensors -m rt_cnn_tf
```

### Properties: inference

```bash
redeem properties inference [CONFIG] [--pretrained <NAME>] [-m <MODEL_PATH>] \
    [--model_arch <ARCH>] [-d <INFERENCE_DATA>] [-o <OUTPUT_FILE>] [--partition <train|validation>]
```

| Argument | Description |
|----------|-------------|
| `--pretrained` | Pretrained model name (for example `redeem-rt`, `redeem-ccs`, `alphapeptdeep-ccs`). Also sets the architecture |
| `-m`, `--model` | Trained model file, or a foundation checkpoint directory |
| `--model_arch` | Same values as for `train` |
| `-d`, `--inference_data` | TSV/CSV for peptdeep models, prepared run YAML for `foundation` |
| `-o`, `--output_file` | Output predictions (`.tsv` or `.csv`) |
| `--partition` | Foundation benchmark partition to predict. The test partition stays closed |

```bash
redeem properties inference inference_config.json --pretrained redeem-rt -d peptides.tsv -o predictions.tsv
```

### Properties: prepare

Builds a foundation benchmark manifest (train/validation/test split) from a prepared run YAML.

```bash
redeem properties prepare <RUN_YAML> -o manifest.tsv [--split-mode sequence] \
    [--validation-fraction 0.1] [--test-fraction 0.1] [--seed 20260831] [--modified-only]
```

`--split-mode` is one of `sequence`, `peptidoform`, `run`, `instrument`,
`modification-signature` or `modification-family`.

### Identify

```bash
redeem identify --catalog catalog.yaml --spectra peaks.tsv \
    --output-hits hits.tsv --output-summary summary.tsv
```

This runs the `foundation_identify_stream` executable, which must be installed next to
`redeem` (it is the `redeem-foundation` example of the same name).

### Classifiers: score

Scores a Percolator `.pin` file with the semi-supervised linear SVM from `redeem-scoring`,
or with any model from `redeem-learners` (`--model-type lda|gbdt|mlp`). The model's
hyperparameters come from the config's `model` object, for example
`{"model_type": "gbdt", "model": {"trees": 30}}`.

```bash
redeem score <PIN> [CONFIG] [-o <OUTPUT>] [--rank-grouping <percolator|spec-id>] \
    [--model-type svm|lda|gbdt|mlp] [--reset] [--dedup] [--no-report]
```

`-o` defaults to stdout. `--no-report` disables the HTML report. `--dedup` deduplicates
PSMs by the rank grouping.

`--reset` (config `"reset": true`) switches FDR control to Percolator-RESET
([Freestone et al.](https://doi.org/10.1101/2023.10.26.564068)): targets and decoys compete
on the initial score first, half of the winning decoy peptides train the model, and the other
half estimate the FDR, each counting as two false targets. Training decoys get q = 1. Its FDR
control does not rely on cross-validation, so prefer it for nonlinear models. With `--reset`
the SVM is the generic `Svm` learner (fixed C) instead of the exact Percolator port.

## Environment variables

| Variable | Default | Description |
|----------|---------|-------------|
| `REDEEM_LOG` | `error,redeem=info` | Log filter in `env_logger` syntax |

```bash
REDEEM_LOG=debug redeem properties inference config.json
```

## License

See the repository [LICENSE](../LICENSE) file.
