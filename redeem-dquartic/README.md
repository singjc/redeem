# redeem-dquartic

Spectrum-conditioned de novo peptide generation for ReDeeM. It holds the discrete
(multinomial) diffusion model that denoises residue/PTM token sequences given an
observed MS/MS spectrum and precursor context.

## Contents

All items live in `redeem_dquartic::denovo::diffusion`.

- `DiffusionCollator`: forward noising process. `new`, `new_open_ptm`, `collate`,
  `collate_random_timesteps`, `collate_all_masked`, `collate_inference_tokens`.
- `DiffusionBatch`: noised and clean token tensors, masks, timesteps and targets.
- `PeptideSpectrumDiffusionModel`: `new`, `new_open_ptm`, `forward_t`, `config`.
  Returns `DiffusionOutput` (token and length logits, spectrum memory and embedding,
  optional open-PTM mass prediction).
- Sampling: `diffusion_reverse_probabilities` marginalizes the analytical posterior
  `q(x_{t-1} | x_t, x0)` over the predicted clean-token distribution.
- Losses: `diffusion_x0_loss`, `diffusion_length_loss`, `diffusion_open_ptm_mass_loss`,
  `diffusion_open_ptm_mass_mae_da`, `spectrum_peptide_alignment_loss`.

### Split with `redeem-foundation`

The building blocks shared with the foundation inverse decoder stay in
`redeem_foundation::diffusion`: `DiffusionConfig`, `DiffusionVocabulary` and the
`DIFFUSION_*` token ids, `SpectrumEncoder` and `SpectrumConditionedDiffusionBlock`.
Foundation's causal decoder (`redeem_foundation::causal`) is built from them. This crate
adds the diffusion-specific model, collator, sampling and losses on top.

## Features

None.

## Usage

```rust,ignore
use candle_core::{DType, Device};
use candle_nn::{VarBuilder, VarMap};
use redeem_dquartic::denovo::diffusion::{
    diffusion_x0_loss, DiffusionCollator, PeptideSpectrumDiffusionModel,
};
use redeem_foundation::diffusion::DiffusionConfig;
use redeem_foundation::model::PrecursorContextBatch;
use redeem_foundation::{Peptidoform, Spectrum, SpectrumCollator};

let device = Device::Cpu;
let config = DiffusionConfig { max_tokens: 24, ..DiffusionConfig::default() };

let spectra = vec![Spectrum::from_pairs([(100.0, 10.0), (250.0, 30.0), (500.0, 20.0)])];
let spectrum = SpectrumCollator::new(config.spectrum.clone())?.collate(&spectra, &device)?;
let peptides = vec![Peptidoform::unmodified("PEPTIDEK")];
let noised = DiffusionCollator::new(config.clone())?.collate_random_timesteps(&peptides, 7, &device)?;
let precursor = PrecursorContextBatch::unknown(1, &device)?;

let varmap = VarMap::new();
let model = PeptideSpectrumDiffusionModel::new(
    config,
    VarBuilder::from_varmap(&varmap, DType::F32, &device),
)?;
let output = model.forward_t(&noised, &spectrum, &precursor, true)?;
let loss = diffusion_x0_loss(&output, &noised)?;
```

## Related crates

- `redeem-foundation`: shared diffusion vocabulary, config, spectrum encoder and
  decoder block, plus `Spectrum`, `SpectrumCollator` and `PrecursorContextBatch`.
- `redeem-nn`: `layers::LayerNorm`.
- `redeem-core`: residue masses and peptidoform types.
