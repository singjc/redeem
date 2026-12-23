# redeem-dquartic

Two diffusion workloads for ReDeeM:

- **DIA MS/MS deconvolution** (`dquartic` binary and the `extract`, `window`, `model`,
  `joint`, `joint_mix`, `train`, `train_joint`, `deconvolve`, `deconvolve_joint` modules):
  raw DIA windows in, one clean pseudo-spectrum per precursor out. Successor of
  [dquartic](https://github.com/Roestlab/diffusion-deconvolution-dia-msms-data). Design,
  experiments and results: [DESIGN.md](DESIGN.md); datasets: [DATASETS.md](DATASETS.md).
- **Spectrum-conditioned de novo peptide generation** (`denovo` module), see
  [De novo peptide diffusion](#de-novo-peptide-diffusion) below.

The crate is `publish = false`: the raw readers come from the git-only
[andes](https://github.com/bigbio/andes) input crate.

## DIA deconvolution

Data: `dquartic extract` converts a raw DIA run (mzML(.gz), Thermo `.raw`, Bruker
`.d`, SCIEX `.wiff`, via the [andes](https://github.com/bigbio/andes) readers) into a
run-level trace store: one zstd Parquet row per scan, peaks snapped to run-level m/z tracks,
isolated single-scan noise dropped, intensities as u16 log codes. The store is written once
per run, so its size does not grow with the number of precursors queried.

Model inputs are assembled from the store on the fly (`window` module), on a time grid of `T`
consecutive cycles of the precursor's own window, with MS1 summed into the same cycles:

- `window::extract`: the precursor as acquired (input for inference).
- `window::pair`: narrow-to-wide training pair. `merge` adjacent narrow windows (e.g. Astral
  2 Th) are summed into one virtual wide window; the target is, for every MS2 (track, cycle),
  the share of signal from the narrow window(s) isolating the precursor.
- `batch::collate`: pads samples into candle tensors (`[B, N, T]` MS2, target, MS1, masks).

Pairs are cheap to build (~900 samples/s at merge 8 on 32 cores, incl. collation), so the
training loop builds them per batch instead of storing them.

```bash
dquartic extract --raw run.raw --out run.parquet [--ppm 20] [--min-points 2]
dquartic pairs --store run.parquet --queries queries.tsv [--merge 8] [--scans 32] \
    [--max-tracks 2048]   # target statistics + loader throughput; --merge 0 = as acquired
```

`queries.tsv` needs the columns `precursor_id`, `mz`, `charge` and `rt` (seconds). Opening a
`.raw` needs the .NET 8 runtime (`DOTNET_ROOT`).

### Model and training

`model::DeconvModel` is a track-set transformer (no diffusion yet; this is the baseline a
diffusion or flow model must beat). Tokens are MS2 tracks, MS1 tracks and one precursor token.
Context (precursor + MS1) and MS2 attend to each other, never MS2 to MS2, so memory is
O(N·M), not O(N²). MS2<->MS1 attention gets a learned per-head bonus for elution-profile
cosine, and each MS2 track sees its best elution match inside vs outside the precursor's own
isolation window. The head predicts, per MS2 (track, cycle), the share in [0, 1] that belongs
to the precursor; the loss is BCE weighted by ln(1 + I). Outputs are `I * share`, so the model
never invents a peak.

```bash
dquartic train --store run.parquet --queries queries.tsv --out runs/train_X \
    [--merge 4,8,12] [--epochs 10] [--lr 1e-3] [--device 0|cpu] [--library lib.parquet]
dquartic deconvolve --store run.parquet --queries queries.tsv --model runs/train_X \
    --out deconv.parquet [--merge 0] [--own-width 2] [--library lib.parquet] \
    [--min-coeluting 4] [--mgf pseudo.mgf] [--mzml pseudo.mzML] [--raw] [--steps 1]
dquartic library --queries queries.tsv --checkpoint <foundation run>/model/best_forward \
    --out lib.parquet [--instrument "Orbitrap Astral"] [--nce 25]
```

Pseudo-spectra for a search engine (targeted): `extract` the raw file into a store, give the
precursors to deconvolute as `queries.tsv` (from a library or a first-pass search; the RT must
be within ~16 cycles), predict their fragments with `library`, then `deconvolve --library lib
--min-coeluting 4 --mgf pseudo.mgf` (and/or `--mzml`). Each spectrum is one precursor: TITLE /
spectrum title = precursor id, PEPMASS / selected ion = query m/z and charge, RT = query RT.
`--min-coeluting 4` skips precursors whose library fragments do not co-elute in the window
(peptide absent at that RT). `--raw` writes the undeconvoluted window instead (baseline).
`scripts/codon_pseudo_search.sbatch` runs both and searches them with Sage;
`scripts/compare_search.py` counts 1% FDR PSMs, matches to the query peptide and entrapment hits.

Library-guided mode: `dquartic library` predicts every query peptide's fragment spectrum
(b/y 1+/2+ and neutral losses) with a redeem foundation checkpoint. With `--library`, each MS2
track gets the predicted relative intensity of the fragment it matches (20 ppm) as a feature
and as a learned prior on its logit. Without a library these are 0 (library-free mode).

The narrow-window target is everything in the precursor's 2 Th window, of which the peptide's
top fragments are typically ~8 %. `--peptide-target 0.8` (with `--library`) keeps as own only
the tracks co-eluting (cosine >= 0.8) with the library-matched fragments, and drops samples where
fewer than 4 matched fragments co-elute (peptide absent at the query RT, ~half of the queries).

`train` holds out 10 % of peptides and reports, per epoch, the validation loss, misassigned
intensity and the cosine of the deconvoluted spectrum to the narrow-window truth, next to two
baselines: raw (no deconvolution) and elution match (a track's share is 1 if its best
elution match lies in the own window). It writes `config.json`, `train_args.json`,
`best/last.safetensors`, `metrics.tsv`, `steps.tsv` and `telemetry/epoch_NNN.json` (fixed
validation examples). `deconvolve` writes one Parquet row per precursor: deconvoluted MS2
(`ms2_mz`, `ms2_int` summed over cycles, mean `ms2_share`, `ms2_share_sd`) and MS1 isotope
traces; with `--merge N` it also scores against the narrow-window truth.

Diffusion (`train --diffusion-steps 8`): the same network denoises each track's share (x0
prediction, cosine schedule, deterministic DDIM from noise at inference). The noise and time
inputs start at zero, so `--init` from a deterministic checkpoint starts from that model.
`deconvolve --samples N` averages N samples and reports their spread per peak as
`ms2_share_sd` (an uncertainty; 0 for deterministic models); `--steps` overrides the DDIM steps.
Result (Astral 01+02, peptide target, 4 epochs, same validation): deterministic 0.648; diffusion
sampled in 1 step 0.666, 8 steps 0.547, mean of 8 samples at 8 steps 0.631. On all 3 replicates
the order flips: deterministic 0.695 (4 epochs) vs 1-step diffusion 0.683 (6 epochs), so the
1-step gain was run-to-run noise. The shares are
nearly unimodal, so samples scatter around the posterior mean and extra steps only add
variance: use `--steps 1` for point estimates, and samples only for `ms2_share_sd`.

Diffusion v2, closer to the original D4 (`--diffusion-map`, `--eps`): diffuse the whole own-MS2
map per (track, cycle), x0 = 2 * own / max_t(window) - 1, conditioned on the window and the
precursor MS1 trace, so each value's signal-to-noise follows its intensity (the v1 per-track
share had to be averaged over cycles to avoid a leak). `--eps` adds a noise head (the original
parameterisation, masked MSE weighted by `--eps-weight`) that drives DDIM; x0 is clamped to
[0, window], so nothing is invented, and the window minus own is the interference ("noise" in
the original). `--ms1-weight` adds the original's MS1 consistency loss: 1 - cosine of the summed
predicted own MS2 chromatogram to the precursor MS1 XIC, which needs no labels.

Result (Astral 3 replicates, each variant initialised from production and trained 2 more
epochs, then all scored on the same validation set, `runs/evals`):

| model | cosine |
|---|---|
| production (start) | 0.701 |
| deterministic, 2 more epochs (control) | **0.707** |
| + MS1 consistency loss (0.3) | 0.693 |
| map diffusion, x0, 1 DDIM step | 0.690 |
| map diffusion, x0, 8 steps / mean of 8 samples | 0.565 / 0.658 |
| map diffusion, eps, 1 / 8 / 32 steps | 0.130 / 0.280 / 0.266 |
| map diffusion, eps, mean of 8 samples at 8 steps | 0.301 |

So with labels, the posterior over shares is close to unimodal: the deterministic model
estimates its mean, which is what spectrum cosine rewards, and every sampling step adds
variance. eps prediction is worse still: at high noise x0 = (x_t - sqrt(1 - a) eps) / sqrt(a)
amplifies the head's error, and more steps do not recover it. Diffusion stays available for
uncertainty (`ms2_share_sd`) and would be the natural fit for a joint assignment of all
precursors in a window (shares summing to at most 1), where the posterior is multimodal; it is
not the way to better point estimates here.

Instrument token (`--instrument-vocab <foundation instrument_context_vocab.tsv> --instrument
KEY[,KEY per store]`): the foundation model's factorised instrument-context embedding (model,
series, vendor, analyzer, activation, FAIMS), added to the precursor token through a gate that
starts at 0, with `--instrument-dropout` replacing a context by its coarser parent so unseen
instruments fall back to series/vendor. `deconvolve --instrument KEY`. Training data for it:
`DATASETS.md`.

### Pretrained model, zero-shot and few-shot

The production checkpoint (`runs/train_52970998`, ProteoBench Astral 15 min, 50 ng, 3
replicates) is meant to be reused, not retrained per experiment. Unseen-dataset check:
`scripts/codon_newdata.sbatch` fetches PXD046285 (Guzman et al. 2024: other lab, HEK, 60 min,
100 ng; 2 Th replicates and a real 8 Th run), extracts stores and builds 57,013 queries from a
Sage `wide_window` search of the 2 Th run. Cosine to the narrow-window truth on held-out
peptides of that run (same split for every row):

| model | cosine |
|---|---|
| raw window / library rule | 0.139 / 0.326 |
| production, zero-shot | 0.723 |
| production + 500 fine-tuning steps (`--init --max-steps 500 --lr 3e-4`, ~10 min) | 0.739 |
| from scratch, 500 steps | 0.656 |
| from scratch, 4 epochs on this run | 0.738 |
| corpus pretrain, zero-shot (epoch 1 / epoch 2) | 0.734 / 0.748 |
| + mixed-instrument stage, zero-shot | **0.759** |

The corpus pretrain (`runs/train_53966906`) starts from production and trains on 12 narrow Astral
stores from 4 other studies (ProteoBench, ci-benchmark, PRIDE-bench D5 and D7; 486,647 items,
union library of 294,550 precursors, instrument token `Orbitrap Astral|hcd`). PXD046285 and its
sibling PXD046283 are held out. After 2 epochs it beats, zero-shot, a model trained on the target
run itself. A second stage (`runs/train_53986514`, 2 epochs) adds 2 Q Exactive HF AIF runs and
one timsTOF diaPASEF run with overlay labels and their own instrument tokens; the narrow Astral
validation goes 0.722 -> 0.733 and the held-out study 0.748 -> 0.759. Part of that is just more
steps, but the other instruments clearly do not dilute the Astral model. The checkpoint for new
data is now
`runs/train_53986514/best.safetensors` (`deconvolve --instrument 'Orbitrap Astral|hcd'`).

So zero-shot (no data from the new setup) is within 0.015 of a model trained on the new run for
4 epochs, and 500 fine-tuning steps match it. Fine-tuning needs only a few hundred steps on any
2 Th run of the new setup (`train --init <run>/best.safetensors --max-steps 500 --warmup 50
--lr 3e-4`).

End to end on the real 8 Th run of PXD046285, zero-shot production model, same 57,013 queries
(from the 2 Th run, so this measures spectrum quality, not discovery) and presence filter for
both (`runs/search_pxd046285_w8_D`):

| | spectra | PSMs 1% | match query | peptides | entrapment (est. FDP) | median peaks |
|---|---|---|---|---|---|---|
| deconvolved | 39,483 | 38,586 | 37,691 | 34,489 | 281 (~1.5%) | 143 |
| raw window | 39,483 | 12,980 | 11,708 | 10,955 | 88 (~1.4%) | 2,048 |

Deconvolving the 57,013 queries took 1,012 s on one A100 (`DEVICE=0`), against 3.6 h on 16 CPU
cores, with identical search results (`runs/search_pxd046285_w8_D_gpu`).

The pretrained models give the same counts (PSMs 1% / peptides / entrapment): corpus 38,601 /
34,515 / 277, mixed-instrument 38,234 / 34,181 / 299, against 38,586 / 34,489 / 281 for
production. With fixed queries this search is saturated (98% of the 39,483 deconvolved spectra
already identify), so it no longer separates models; cosine to the narrow-window truth does.

#### Discovery: pseudo-spectra must not see the candidate peptide

`scripts/codon_discovery.sbatch` uses nothing but the 8 Th run: a Sage `wide_window` search is the
baseline, its target candidates up to q 0.1 (61,473 precursors, entrapment kept) are deconvolved
(`runs/train_53986514`) and the pseudo-spectra re-searched (`runs/discovery_pxd046285_w8`):

| peptides at 1% | peptides | entrapment hits (share) |
|---|---|---|
| direct Sage `wide_window` | 33,269 | 982 (3.0%) |
| pseudo-spectra, model | 32,779 | 4,071 (12.4%) |
| pseudo-spectra, raw window | 11,494 | 424 (3.7%) |
| model only (not in direct) | 7,128 | 3,652 (51%) |

The model's extra peptides are about half entrapment, so they are essentially all false. The
reason is the library input: the model sees which MS2 tracks are predicted fragments of the query
(`ms2_lib`, also a direct prior on the logits), so for a wrong candidate it keeps the peaks that
look like that candidate and the pseudo-spectrum confirms it. With queries that are already
confident (the 2 Th IDs above) this does not show, because the candidates are right. So: the
library model is for targeted use (known precursors, quantification, cleaner spectra for
confident IDs), and FDR must then come from decoy queries run through dquartic, not from a
re-search. For discovery, `train --no-lib-input` removes the library from the model's inputs
(the library still defines the training target), so shares depend only on co-elution and
m/z, not on the candidate's sequence.

The same weakness shows without any search: moving each held-out query 120-600 s away from its
elution (`own_fraction` on absent queries, printed by every `train` run) leaves the share of window
intensity the model assigns almost unchanged:

| model | own intensity, real queries | own intensity, absent queries |
|---|---|---|
| production | 0.027 | 0.018 |
| corpus pretrain | 0.032 | 0.023 |
| + mixed-instrument stage | 0.033 | 0.025 |

Training only ever saw precursors that are there, so the model never learned to return nothing.
`train --negatives F` turns a fraction F of training items into such absent queries with an all-zero
target.

Without the library input (`runs/train_55748570`: `--no-lib-input`, 30k steps from the
mixed-instrument checkpoint):

| | library model | no library input |
|---|---|---|
| held-out cosine (PXD046285) | 0.759 | 0.655 |
| own intensity, real / absent queries | 0.033 / 0.025 | 0.031 / 0.021 |
| discovery: pseudo-spectra peptides (entrapment share) | 32,779 (12.4%) | 26,862 (3.3%) |
| discovery: peptides not in direct Sage (entrapment) | 7,128 (51%) | 2,450 (31%) |

Without the library the pseudo-spectra are honest again (3.3% entrapment, like direct Sage's
3.0%), at a cost of 0.10 cosine: much of the library model's accuracy was the library telling it
which peaks belong to the peptide. Its extra peptides over direct Sage are still mostly false,
so on Sage's own candidates it does not add identifications.

With 20% absent-precursor negatives (`runs/train_55923301`, `--no-lib-input --negatives 0.2`) the
model learns presence at no cosine cost: held-out cosine 0.657 (0.655 without), own intensity
0.028 for real queries against 0.009 for absent ones (was 0.031 / 0.021).

#### Discovery from MS1 features, no peptide hypothesis

`QUERY_SOURCE=features` takes the queries from biosaur2 MS1 isotope features of the 8 Th run
(260,464 features, charge 2-4, 3 min) instead of from a search; nothing upstream of the final
Sage search knows a sequence. No-library model (`runs/train_55748570`), peptides at 1%:

| | peptides | entrapment (share) |
|---|---|---|
| direct Sage `wide_window` | 33,269 | 982 (3.0%) |
| pseudo-spectra from MS1 features, model | **40,348** | 426 (**1.1%**) |
| pseudo-spectra from MS1 features, raw window | 8,611 | 102 (1.2%) |
| direct + model | 46,127 | 1,360 (2.9%) |
| model only (not in direct) | 12,858 | 378 (2.9%) |

The negatives model (`runs/train_55923301`) gives the same picture: 39,858 peptides at 1.0%
entrapment, 12,655 not in the direct search. Better presence does not change the identification
count, because Sage's own FDR already drops the empty pseudo-spectra of absent features; its
value is a usable presence score for filtering before the search.

This is the result dquartic is for: from the raw 8 Th run alone, the deconvolved pseudo-spectra
identify 21% more peptides than Sage's own wide-window search at a third of its entrapment rate,
and the union adds 12,858 peptides (+39%) at the direct search's error level. For comparison, the
same model on Sage's q <= 0.1 candidates (`runs/discovery_pxd046285_w8_nolibneg`, negatives
model) gives 25,683 peptides at 1.8%: feature queries are both more complete and cleaner than
re-scoring a search's own candidates.

Longer training helps the no-library model (`runs/train_56576931`, 4 more epochs on all 54 stores
with negatives): narrow validation 0.550 -> 0.573, held-out cosine 0.657 -> **0.684**, presence
0.029 / 0.007 for real / absent queries. MS1-feature discovery on the 8 Th run: **40,390**
peptides at 1.0% entrapment (13,033 not in direct Sage, 2.7%), the best so far. A larger model
from scratch (`runs/train_57510884`: dim 256, 6 layers, 11.9M parameters, batch 16) finished at
0.545 narrow validation and 0.624 held-out cosine, with real / absent intensity fractions of
0.023 / 0.005. On the same 8 Th MS1-feature benchmark it found 39,313 peptides at 1.0%
entrapment (12,261 not in direct Sage, 2.7%). It took 5 h to deconvolve all 260,464 feature
queries. The smaller checkpoint remains the best tested model. This comparison does not
isolate model size because the larger model was trained from scratch.

`train --overlay S` makes labels from any DIA run (no 2 Th run needed): the precursor's windows
plus the same windows shifted by 30..S s as not-own signal. Validation still scores real
narrow-to-wide pairs. Overlay labels alone transfer only partly (Astral 01+02, 4 epochs: 0.546
vs 0.648 with real pairs), but as pretraining they make fine-tuning cheap: overlay model + 500
real steps reaches 0.642, against 0.579 for 500 steps from scratch and 0.648 for 4 full epochs.
So a new instrument or method without 2 Th runs can be pretrained on its own DIA runs, then
fine-tuned on one short narrow-window run.

### Dashboards (Trackio)

`scripts/dquartic_trackio_sync.py` logs `steps.tsv` (train/*), `metrics.tsv` (val/*) and the
telemetry examples (deconv/*: MS1 / input / target / predicted MS2 peak maps, a
target-vs-predicted mirror spectrum and XICs per example, plus a table) into the Trackio
project `redeem-dquartic`. It reuses the foundation sync helpers. On Codon,
`scripts/trackio_follow.sh` keeps every `runs/train_*` synced into the shared foundation
Trackio directory; serve it with `trackio.show(project="redeem-dquartic", server_port=7861)`
and tunnel `ssh -L 7861:127.0.0.1:7861 codon-slurm-login-02`.

The store layout is documented in [`src/extract.rs`](src/extract.rs).
`scripts/inspect_traces.py` prints per-column sizes and assembles one window in numpy.
`scripts/codon_*.sbatch` build, extract, sweep and train on Codon.

## De novo peptide diffusion

Spectrum-conditioned de novo peptide generation for ReDeeM. It holds the discrete
(multinomial) diffusion model that denoises residue/PTM token sequences given an
observed MS/MS spectrum and precursor context.

### Contents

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

#### Split with `redeem-foundation`

The building blocks shared with the foundation inverse decoder stay in
`redeem_foundation::diffusion`: `DiffusionConfig`, `DiffusionVocabulary` and the
`DIFFUSION_*` token ids, `SpectrumEncoder` and `SpectrumConditionedDiffusionBlock`.
Foundation's causal decoder (`redeem_foundation::causal`) is built from them. This crate
adds the diffusion-specific model, collator, sampling and losses on top.

### Features

None specific to `denovo`. The crate-level `cuda` feature enables CUDA for candle,
`redeem-nn` and `redeem-foundation`.

### Usage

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

### Related crates

- `redeem-foundation`: shared diffusion vocabulary, config, spectrum encoder and
  decoder block, plus `Spectrum`, `SpectrumCollator` and `PrecursorContextBatch`.
- `redeem-nn`: `layers::LayerNorm`.
- `redeem-core`: residue masses and peptidoform types.
