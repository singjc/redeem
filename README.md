<p align="center">
  <img src="img/redeem_logo_new_dark.png#gh-light-mode-only" alt="ReDeeM logo" width="500">
  <img src="img/redeem_logo_new.png#gh-dark-mode-only" alt="ReDeeM logo" width="500">
</p>

---

# ReDeeM: Repository for Deep Learning Models for Mass Spectrometry

[![Rust](https://github.com/singjc/redeem/actions/workflows/rust.yml/badge.svg)](https://github.com/singjc/redeem/actions/workflows/rust.yml)
[![PyPI](https://img.shields.io/pypi/v/redeem_properties.svg)](https://pypi.org/project/redeem_properties/)
[![Docs](https://img.shields.io/badge/docs-latest-blue.svg)](https://redeem-properties.readthedocs.io/)

ReDeeM is a Rust workspace for mass spectrometry proteomics, providing deep learning models for peptide property prediction and machine learning classifiers for PSM rescoring.

## Crates

| Crate | Description | Status | Docs |
|-------|-------------|--------|------|
| [`redeem-cli`](redeem-cli/) | Command-line interface for ReDeeM | [![Crates.io](https://img.shields.io/crates/v/redeem-cli.svg)](https://crates.io/crates/redeem-cli) | [README](redeem-cli/) · [Releases](https://github.com/singjc/redeem/releases) |
| [`redeem-properties`](redeem-properties/) | Peptide property prediction (RT, CCS, MS2); re-exports `redeem-peptdeep` and `redeem-foundation` | [![Crates.io](https://img.shields.io/crates/v/redeem-properties.svg)](https://crates.io/crates/redeem-properties) | [README](redeem-properties/) |
| [`redeem-properties-py`](redeem-properties-py/) | Python bindings for `redeem-properties` via PyO3 | [![PyPI](https://img.shields.io/pypi/v/redeem_properties.svg)](https://pypi.org/project/redeem_properties/) | [README](redeem-properties-py/) · [Docs](https://redeem-properties.readthedocs.io/) |
| [`redeem-peptdeep`](redeem-peptdeep/) | AlphaPeptDeep-compatible RT/CCS/MS2 models (CNN-LSTM, CNN-Transformer, BERT) | [![Crates.io](https://img.shields.io/crates/v/redeem-peptdeep.svg)](https://crates.io/crates/redeem-peptdeep) | [README](redeem-peptdeep/) |
| [`redeem-foundation`](redeem-foundation/) | Foundation peptide model: multi-task prediction, identification, ONNX export | [![Crates.io](https://img.shields.io/crates/v/redeem-foundation.svg)](https://crates.io/crates/redeem-foundation) | [README](redeem-foundation/) · [Model notes](redeem-foundation/docs/) |
| [`redeem-dquartic`](redeem-dquartic/) | Spectrum-conditioned de novo peptide diffusion (model, sampling, losses) | [![Crates.io](https://img.shields.io/crates/v/redeem-dquartic.svg)](https://crates.io/crates/redeem-dquartic) | [README](redeem-dquartic/) |
| [`redeem-foundation-featurizer`](redeem-foundation-featurizer/) | Candle-free peptide graph featurizer for the Foundation model | [![Crates.io](https://img.shields.io/crates/v/redeem-foundation-featurizer.svg)](https://crates.io/crates/redeem-foundation-featurizer) | [README](redeem-foundation-featurizer/) |
| [`redeem-scoring`](redeem-scoring/) | Semi-supervised PSM rescoring: in-process Percolator (byte-identical to andes) plus a generic `Learner` path (LDA, add your own) | [![Crates.io](https://img.shields.io/crates/v/redeem-scoring.svg)](https://crates.io/crates/redeem-scoring) | [README](redeem-scoring/) |
| [`redeem-learners`](redeem-learners/) | Non-linear rescoring models for `redeem-scoring` (gradient-boosted trees, MLP) | [![Crates.io](https://img.shields.io/crates/v/redeem-learners.svg)](https://crates.io/crates/redeem-learners) | [README](redeem-learners/) |
| [`redeem-io`](redeem-io/) | Header aliasing, MS2 library and transition-table parsing | [![Crates.io](https://img.shields.io/crates/v/redeem-io.svg)](https://crates.io/crates/redeem-io) | [README](redeem-io/) |
| [`redeem-foundation-onnx`](redeem-foundation-onnx/) | ONNX export of trained Foundation checkpoints (`foundation_export_onnx`) | *Not published* | [README](redeem-foundation-onnx/) |
| [`redeem-onnx`](redeem-onnx/) | ONNX export primitives (tensor table, graph helpers); sole owner of the git `candle-onnx-export` dependency | *Not published* | [README](redeem-onnx/) |
| [`redeem-progress`](redeem-progress/) | Shared indicatif progress bars for ReDeeM crates | [![Crates.io](https://img.shields.io/crates/v/redeem-progress.svg)](https://crates.io/crates/redeem-progress) | [README](redeem-progress/) |
| [`redeem-nn`](redeem-nn/) | Reusable candle building blocks: layers, attention, transformer, BiLSTM, AdamW, LR schedules | [![Crates.io](https://img.shields.io/crates/v/redeem-nn.svg)](https://crates.io/crates/redeem-nn) | [README](redeem-nn/) |
| [`redeem-core`](redeem-core/) | Peptide types, modified-sequence parsing, masses, CCS/mobility, prediction traits (no candle) | [![Crates.io](https://img.shields.io/crates/v/redeem-core.svg)](https://crates.io/crates/redeem-core) | [README](redeem-core/) |

All crates and the Python package share one version, `[workspace.package] version` in the root `Cargo.toml`. To release, create a GitHub release in the UI (or `gh release create vX.Y.Z`) with a new tag `vX.Y.Z`; no bump commit is needed first. The release builds (wheels, CLI binaries, Docker) stamp the tag's version, and the *Version* workflow commits it back to the default branch. Pushing a bare tag is not enough, because a release created by a workflow does not start the release workflows. Builds fail if the version is below what PyPI or crates.io already have. crates.io stays manual: run *Publish Crates* from the release tag. To bump by hand, run `python scripts/set_version.py minor` (or `major`, `patch`, `X.Y.Z`), or run the *Version* workflow.

## Installation

### Rust

All crates except `redeem-properties-py` (PyPI) and the two ONNX export crates are on crates.io.

```toml
[dependencies]
redeem-properties = "0.2"
redeem-scoring = "0.2"
```

### Python

```bash
pip install redeem_properties
```

For DataFrame output support:

```bash
pip install "redeem_properties[pandas]"   # or [polars]
```

## Quick Example

### Python

```python
import redeem_properties as rp

# Create a unified predictor (loads pretrained models by default)
model = rp.PropertyPrediction()

peptides = [
    "SKEEET[+79.9663]SIDVAGKP",
    "LPILVPSAKKAIYM",
    "RTPKIQVYSRHPAE",
]

df = model.predict_df(
    peptides,
    charges=[2, 3],
    nces=20,
    instruments="timsTOF",
    annotate_mz=True,
    annotate_mobility=True
)
```

```python
>>> df.head()
                    peptide  charge  nce instrument         rt         ccs  ion_mobility  precursor_mz ion_type  fragment_charge  ordinal    intensity          mz
0  SKEEET[+79.9663]SIDVAGKP       2   20    timsTOF  26.884516  535.355408      1.324961     785.35581        b                1        2   790.534363  216.134268
1  SKEEET[+79.9663]SIDVAGKP       2   20    timsTOF  26.884516  535.355408      1.324961     785.35581        b                1        3   822.035767  345.176861
2  SKEEET[+79.9663]SIDVAGKP       2   20    timsTOF  26.884516  535.355408      1.324961     785.35581        b                1        4  1272.754517  474.219454
3  SKEEET[+79.9663]SIDVAGKP       2   20    timsTOF  26.884516  535.355408      1.324961     785.35581        b                1        5  1806.533691  603.262047
4  SKEEET[+79.9663]SIDVAGKP       2   20    timsTOF  26.884516  535.355408      1.324961     785.35581        y                1        9   218.158798  967.449573
```

See the [Python bindings README](redeem-properties-py/README.md) for full usage, including MS2 prediction, DataFrame output, and the unified `PropertyPrediction` helper.

### Rust

```rust,ignore
use candle_core::Device;
use redeem_properties::core::PredictionInput;
use redeem_properties::models::property_model::{PropertyKind, PropertyModel};
use redeem_properties::pretrained::{locate_pretrained_model, PretrainedModel};

let model_path = locate_pretrained_model(PretrainedModel::RedeemRtCnnTf)?;
let model = PropertyModel::load(PropertyKind::RT, &model_path, None, "rt_cnn_tf", Device::Cpu)?;

let outputs = model.predict(&[PredictionInput::unmodified("PEPTIDEK")])?;
println!("rt={:?}", outputs[0].rt);
```

See each crate's README for detailed API documentation and examples.
