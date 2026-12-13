# redeem-tracescore

TraceScore scores candidate DIA peak groups from their extracted signal. OpenDIA writes, for every
candidate window, a fragment tensor, MS1 traces, fragment metadata, window scalars and run
descriptors. This crate reads those dumps, trains the model on consensus labels (windows that
OpenDIA and DIA-NN both accept at the same apex), predicts, and exports an ONNX graph that OpenDIA
loads. The model does not see the peptide sequence.

## Model

| Part | Input | Operation |
|---|---|---|
| Fragment encoder | `frag [B,12,32,8]` | Two 1-D convolutions over RT per fragment, ion mobility bins as channels, then a projection to 192. The normalised fragment metadata is added. |
| Fragment attention | 2 blocks | Self-attention across the 12 fragment slots. Each key gets the bias `log(library fraction + 1e-4)`, so empty slots are nearly masked. |
| Pooling | | Weighted sum of the slots with the softmax of the same bias. |
| MS1 branch | `ms1 [B,3,32]` | One convolution and a projection to 64. |
| Context | `scalars [B,K]` | Normalised scalars, projection to 64. |
| FiLM | `run [B,R]` | Scale and shift of the fused vector from the normalised run descriptors. |
| Heads | | `logit [B]` (MLP) and `embedding [B,32]` (linear). |

Normalisation statistics come from the training data and are part of the checkpoint and of the
ONNX graph, so OpenDIA feeds raw values (NaN replaced by 0). Constant columns and columns with
`mask` in the name get an inverse SD of 0 and have no effect.

## Training

Loss: binary cross-entropy on labelled windows plus 0.5 x a listwise term. The listwise term is
the cross-entropy of the consensus window among all windows of its target-decoy pair group, so the
right peak must beat the other peaks of the target and the decoy windows. Batches hold whole pair
groups. AdamW, linear warmup, cosine decay, Poisson thinning of half the windows (signal scaled to
5 % to 100 %), early stop on the validation AUC of a 5 % group-wise split.

## Usage

```bash
redeem tracescore train  --manifest D2.json D3.json --out runs/v0
redeem tracescore eval   --model runs/v0/best --manifest D7.json --out runs/v0/pred/D7
redeem tracescore export --model runs/v0/best --out runs/v0/tracescore.onnx
```

A manifest is a JSON list of `{"dataset", "stem", "labels"}`. `stem` is the dump prefix
(`<stem>.frag.f16`, `.ms1.f16`, `.fmeta.f32`, `.scalars.f32`, `.v2.json`, compact layout). `labels`
is a TSV with the columns `row`, `label` (1, 0, or -1 for not trained) and `group` (pair key).
`eval` writes `<stem name>.pred.f32` with `[n, 1 + E]` float32 values (column 0 is the logit).
`export` also writes `<out>.json` with the scalar and run descriptor names in input order.

Build with `--features cuda` for GPU training. `--arch` picks `small` (default), `tiny` or `base`. `scripts/parity.py` compares candle and ONNX Runtime
outputs on the files that `tests/end_to_end.rs` writes when `TRACESCORE_PARITY_DIR` is set.

`--drop-scalar rt_error` hides window scalars from the model (their normalisation scale is set
to 0, also in the exported ONNX graph).

## Dashboards (Trackio)

`train` writes, next to `train_log.tsv` (per epoch: losses, validation AUC, BCE, top-1 share
and decoy-win share of pair groups with a positive):

- `steps.tsv`: loss, BCE, listwise loss, learning rate and steps per second every 100 steps.
- `telemetry/epoch_NNN.json`: a sample of up to 20 000 validation logits with labels and
  decoy flags, and 8 fixed validation pair groups with the fragment and MS1 traces, library
  intensities, scalars and logit of each window.

`scripts/tracescore_trackio_sync.py` logs these files into the Trackio project
`redeem-tracescore`: train/* curves, val/* curves, logit histograms and ROC curves per epoch,
and one figure per example group (traces of the best positive and the best decoy window, and
the logits of all windows of the group). It also logs held-out results (`eval_<DS>.txt` of
eval_tdc.py and `combo_<DS>.txt` of combo_grid4.py) as heldout/*. Older runs without
telemetry still get their curves. The `labels` TSV may have a `decoy` column (1 for decoy
windows). Without it, the decoy panels stay empty. On Codon, `scripts/trackio_follow.sh` keeps
every run under `train/runs/` synced into the shared foundation Trackio directory. Serve it with
`trackio.show(project="redeem-tracescore", server_port=7862)` and tunnel
`ssh -L 7862:127.0.0.1:7862 codon-slurm-login-03`.
