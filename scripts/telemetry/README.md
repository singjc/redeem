# Foundation training telemetry (Trackio)

Live dashboards for `redeem properties train` foundation runs: loss and metric curves,
weight norms and histograms, held-out predictions against targets, embeddings, and
spectrum-to-peptide (inverse) cases. Everything runs locally (no account needed). The
dashboard can later be pushed to a private Hugging Face Space.

## 1. Enable telemetry in the training config (optional)

Loss and metric curves come from `training_history.tsv` and `validation_metrics.tsv`,
which every run writes. Turn on the richer per-epoch dump in the `foundation` block:

```json
"foundation": {
  "...": "...",
  "telemetry": {}
}
```

`{}` uses the defaults below. Any field can be overridden:

| field | default | meaning |
|---|---|---|
| `every_n_epochs` | 1 | write after every N-th epoch |
| `forward_records` | 256 | fixed, evenly spaced Validation records for RT/CCS/MS2 plots and embeddings |
| `ms2_examples` | 24 | leading forward records that also store full observed/predicted MS2 |
| `inverse_records` | 128 | fixed spectrum-bearing Validation records for inverse cases and retrieval |
| `generation_records` | 16 | leading inverse records that are also greedily decoded |
| `retrieval_top_k` | 5 | retrieval candidates stored per spectrum |
| `spectrum_peaks` | 80 | most intense observed peaks stored per spectrum |
| `histogram_bins` | 64 | bins per weight histogram |
| `embeddings` | true | store embedding vectors |

Each epoch writes `<output>/telemetry/epoch_NNN.json` (a few MB with the defaults). The
samples are fixed before epoch 1, so every epoch reports the same records. Telemetry runs
without gradients, does not change training, and a failure is logged as
`foundation_telemetry_warning` instead of stopping the run. Retrieval ranks here are
among the inverse sample's peptides (128 candidates by default), so they are not the
same number as the per-batch `retrieval_mrr` in `validation_metrics.tsv`.

## 2. Sync runs into Trackio

```bash
python -m venv venv && venv/bin/pip install trackio==0.46.0 plotly matplotlib numpy pyyaml
export TRACKIO_DIR=/path/to/shared/trackio
venv/bin/python scripts/telemetry/foundation_trackio_sync.py --project redeem-foundation \
    --group dynlen /runs/run_terminal_sin_123/model baseline=/runs/run_legacy64_456/model --follow
```

- Arguments are training output directories, optionally `NAME=PATH`. Without a name,
  `.../run_X_JOB/model` becomes `run_X_JOB`.
- Each epoch is logged once at `step=epoch`. State lives in `$TRACKIO_DIR/redeem_sync_state/`,
  so reruns and restarts only add new epochs. Runs without telemetry still get all curves,
  so finished runs can be backfilled.
- `--follow` polls every `--interval` seconds (default 120).
- Backfill of older runs: any output directory with `training_history.tsv` works. Runs
  without `validation_metrics.tsv` (older binaries, packaged models) get their loss curves
  only; the config comes from `training.yaml` or `training_config.json`. Runs trained
  without `telemetry:` have no weight, sample, embedding or inverse panels.
- `--projector-dir DIR` also writes TensorBoard Embedding Projector files
  (Projector tab) for an interactive 3D embedding view, one directory per
  `<run>/epoch_NNN`. If `tensorboard` is installed in the sync venv, each epoch
  directory gets an empty event file so `tensorboard --logdir DIR` lists every epoch as a
  run. Otherwise open one epoch: `tensorboard --logdir DIR/<run>/epoch_NNN`.
- The checkpoint advances only after Trackio has flushed an epoch without a data-loss
  warning; otherwise the epochs are retried on the next poll, so a crash never loses one
  (at worst a step is logged twice).

Dashboard keys:

| prefix | content |
|---|---|
| `loss/*`, `metrics/*` | training/validation losses and native-unit Validation metrics |
| `train/*` | learning rate and global update |
| `weights/*`, `weights_l2/*`, `weights_l2_change/*`, `weights_hist/*` | global and per-module L2 norm, relative change since the previous telemetry epoch, histograms of the largest tensors |
| `sample/*`, `val/*` | sample RT/CCS MAE, MS2 cosine; predicted-vs-target scatters (hover shows the peptidoform); MS2 observed-vs-predicted mirror plots |
| `embeddings/*` | PCA of pooled encoder and contrastive embeddings (colored by RT and length); paired spectrum/peptide projections |
| `inverse/*` | sample top-1/top-5/MRR, NLL, generation exact, I/L-equivalent and failed-decode rates (failed decodes count as wrong), a table of all inverse cases (true peptide, rank, top-k, generated), annotated spectra (peaks explained by the true vs generated peptide) |

## 3. View

Add `--serve 7860` to the sync command: it serves the dashboard on 127.0.0.1:7860 and
keeps following. Run it on one login node (for example in `tmux`), then tunnel from your
laptop with `ssh -L 7860:127.0.0.1:7860 <that-login-node>` and open http://127.0.0.1:7860.
`TRACKIO_DIR=... trackio show --project redeem-foundation` also works for a one-off view.

To share a URL instead, create a free Hugging Face account and run
`trackio sync --project redeem-foundation --space-id <user>/redeem-trackio --private`
(or pass `--space-id` to the sync script, which creates the Space as private). Trackio
does not change the visibility of an existing Space, so check that one yourself.

## Tests

```bash
venv/bin/python -m pip install pytest
venv/bin/python -m pytest scripts/telemetry/test_foundation_trackio_sync.py
cargo test -p redeem-properties --lib telemetry
```
