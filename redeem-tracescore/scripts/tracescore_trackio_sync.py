#!/usr/bin/env python3
"""Sync TraceScore training runs (`redeem tracescore train --out DIR`) into Trackio dashboards.

Reads, per run directory:
  steps.tsv                 training loss / lr / throughput every 100 steps        -> train/*
  train_log.tsv             per-epoch losses and validation AUC, BCE, top-1 and decoy-win
                            share of pair groups                                     -> val/*
  telemetry/epoch_NNN.json  validation score sample and fixed pair-group examples    -> val/*, examples/*
  eval_<DS>.txt, combo_<DS>.txt  held-out results of eval_tdc.py / combo_grid4.py   -> heldout/*

Per telemetry epoch: logit histograms (positives, target negatives, decoys), ROC curves
(positives against all negatives and against decoys), and one figure per example pair group:
fragment and MS1 traces of the best positive window and of the best decoy window, plus the
logits of every kept window of the group. Runs without telemetry still get the loss and
metric curves, so older runs can be backfilled. Everything is logged at the global step.

  TRACKIO_DIR=/nfs/research/juan/singj/foundation_trackio_20261209/trackio \\
    venv/bin/python tracescore_trackio_sync.py runs/v1d-s runs/r3c --follow

Generic pieces (state files, Trackio flush checks, run naming, figure encoding) are reused
from scripts/telemetry/foundation_trackio_sync.py.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "telemetry"))
import foundation_trackio_sync as fts  # noqa: E402

KINDS = (("positive", "tab:green"), ("target negative", "0.55"), ("decoy", "tab:red"))


def read_rows(path: Path) -> list[dict]:
    """Complete rows of a TSV written while training (a partial last line is skipped)."""
    if not path.exists():
        return []
    lines = path.read_text().splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):
        lines.pop()
    if len(lines) < 2:
        return []
    header = lines[0].rstrip("\n").split("\t")
    rows = []
    for line in lines[1:]:
        cells = line.rstrip("\n").split("\t")
        if len(cells) != len(header) or cells == header:
            continue
        row = {}
        for key, cell in zip(header, cells):
            try:
                value = float(cell)
                row[key] = value if math.isfinite(value) else None
            except ValueError:
                row[key] = None
        rows.append(row)
    return rows


def run_config(run_dir: Path) -> dict:
    config = {}
    path = run_dir / "train_config.json"
    if path.exists():
        config.update({f"train.{k}": v for k, v in json.loads(path.read_text()).items()})
    path = run_dir / "best" / "model.json"
    if path.exists():
        # Architecture only: the normalisation vectors are long and not useful as config.
        model = json.loads(path.read_text())
        model = model.get("config", model)
        config.update({f"model.{k}": v for k, v in model.items() if isinstance(v, (int, float, str, bool))})
    return config


# ----------------------------------------------------------------------------- telemetry


def kind(label: int, decoy: bool) -> str:
    return "decoy" if decoy else ("positive" if label == 1 else "target negative")


def roc(pos: np.ndarray, neg: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    scores = np.concatenate([pos, neg])
    truth = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
    order = np.argsort(-scores, kind="stable")
    tp, fp = np.cumsum(truth[order]), np.cumsum(1 - truth[order])
    tpr, fpr = tp / max(len(pos), 1), fp / max(len(neg), 1)
    return np.r_[0, fpr], np.r_[0, tpr], float(np.trapezoid(np.r_[0, tpr], np.r_[0, fpr]))


def score_figures(sample: dict, epoch: int) -> tuple[dict, dict]:
    plt = fts._plt()
    logit = np.asarray(sample["logit"], dtype=float)
    label = np.asarray(sample["label"])
    decoy = np.asarray(sample["decoy"], dtype=bool)
    masks = {"positive": (label == 1) & ~decoy, "target negative": (label == 0) & ~decoy, "decoy": decoy}
    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.linspace(np.percentile(logit, 0.5), np.percentile(logit, 99.5), 80) if logit.size else 10
    for name, color in KINDS:
        if masks[name].any():
            ax.hist(logit[masks[name]], bins=bins, density=True, histtype="step", lw=1.5, color=color,
                    label=f"{name} ({masks[name].sum()})")
    ax.set(yscale="log", xlabel="logit", ylabel="density", title=f"Validation logits, epoch {epoch}")
    ax.legend(fontsize=8)
    figures = {"val/logit_hist": fts.figure_image(fig, caption=f"epoch {epoch}")}

    scalars = {}
    fig, ax = plt.subplots(figsize=(5, 5))
    pos = logit[masks["positive"]]
    for name, neg in (("all negatives", logit[label == 0]), ("decoys", logit[decoy])):
        if pos.size and neg.size:
            fpr, tpr, area = roc(pos, neg)
            ax.plot(fpr, tpr, lw=1.5, label=f"vs {name}: AUC {area:.4f}")
            scalars[f"val/sample_auc_vs_{name.replace(' ', '_')}"] = area
    ax.plot([0, 1], [0, 1], color="0.8", lw=0.8, ls="--")
    ax.set(xscale="log", xlim=(1e-4, 1), xlabel="false positive rate (log)", ylabel="true positive rate",
           title=f"Validation ROC, epoch {epoch}")
    ax.legend(fontsize=8, loc="lower right")
    figures["val/roc"] = fts.figure_image(fig, caption=f"epoch {epoch}")
    return figures, scalars


def trace_panel(ax, window: dict, title: str):
    frag = np.asarray(window["frag"], dtype=float)
    ms1 = np.asarray(window["ms1"], dtype=float)
    lib = np.asarray(window["lib"], dtype=float)
    t = np.arange(frag.shape[1])
    order = np.argsort(-lib)
    colors = fts._plt().cm.viridis(np.linspace(0, 0.9, len(order)))
    peak = max(frag.max(initial=0), 1e-12)
    for c, f in zip(colors, order):
        if frag[f].any() or lib[f] > 0:
            ax.plot(t, frag[f] / peak, color=c, lw=1.2)
    if ms1[0].any():
        ax.plot(t, ms1[0] / ms1[0].max(), color="k", lw=1.5, ls="--", label="MS1 mono")
        ax.legend(fontsize=7, loc="upper right")
    ax.set(title=title, xlabel="RT bin", ylabel="relative intensity", ylim=(-0.02, 1.05))


def example_figure(group: dict, names: list[str], epoch: int):
    plt = fts._plt()
    windows = group["windows"]
    rt_i = names.index("rt_error") if "rt_error" in names else None
    rt = lambda w: f", rt_error {w['scalars'][rt_i]:.3f}" if rt_i is not None else ""
    best = lambda k: max((w for w in windows if kind(w["label"], w["decoy"]) == k), key=lambda w: w["logit"],
                         default=None)
    pos, dec = best("positive"), best("decoy")
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2), gridspec_kw={"width_ratios": [1, 1, 0.9]})
    for ax, w, name in ((axes[0], pos, "positive"), (axes[1], dec, "decoy")):
        if w is None:
            ax.set_axis_off()
            continue
        trace_panel(ax, w, f"best {name}: logit {w['logit']:.2f}{rt(w)}")
    ax = axes[2]
    for i, w in enumerate(windows):
        ax.bar(i, w["logit"], color=dict(KINDS)[kind(w["label"], w["decoy"])])
    for name, color in KINDS:
        ax.bar(0, 0, color=color, label=name)
    ax.axhline(0, color="k", lw=0.5)
    ax.set(xlabel="window (positives first, then by logit)", ylabel="logit", title="All kept windows")
    ax.legend(fontsize=7)
    margin = pos["logit"] - dec["logit"] if pos and dec else float("nan")
    fig.suptitle(f"epoch {epoch}: {group['run']}  positive - decoy margin {margin:+.2f}", fontsize=11)
    fig.tight_layout()
    row = [group["run"], len(windows), round(pos["logit"], 3) if pos else None,
           round(dec["logit"], 3) if dec else None, round(margin, 3),
           round(pos["scalars"][rt_i], 4) if pos and rt_i is not None else None,
           round(dec["scalars"][rt_i], 4) if dec and rt_i is not None else None]
    return fts.figure_image(fig, caption=f"{group['run']} (epoch {epoch})"), row, margin


def telemetry_payload(path: Path, args) -> dict:
    import trackio

    data = json.loads(path.read_text())
    if data.get("schema") != "redeem.tracescore.telemetry/v1":
        raise ValueError(f"unknown schema {data.get('schema')}")
    figures, payload = score_figures(data["sample"], data["epoch"])
    payload |= figures
    rows, margins = [], []
    for i, group in enumerate(data["groups"]):
        image, row, margin = example_figure(group, data["scalar_names"], data["epoch"])
        rows.append(row)
        margins.append(margin)
        if i < args.images:
            payload[f"examples/group_{i:02d}"] = image
    if rows:
        payload["examples/table"] = trackio.Table(
            columns=["run", "windows", "best_positive", "best_decoy", "margin", "positive_rt_error",
                     "decoy_rt_error"], data=rows)
        payload["examples/margin_mean"] = float(np.nanmean(margins))
    return payload


# ----------------------------------------------------------------------------- held-out results


def heldout_results(run_dir: Path) -> dict[str, dict]:
    """Per dataset: IDs at 1 % paired TDC of model and network score (the dataset total table
    of eval_tdc.py) and the combo gain of combo_grid4.py."""
    out = {}
    for path in sorted(run_dir.glob("eval_*.txt")):
        ds = path.stem[len("eval_"):]
        rows = [re.split(r"\s*┆\s*", line.strip("│ \n")) for line in path.read_text().splitlines()
                if line.startswith("│") and "┆" in line]
        res = {}
        for cells in rows:  # the totals table comes last and overwrites the per-run rows
            if len(cells) == 6 and cells[1] in ("model", "network_score", "score"):
                try:
                    ids, auc = float(cells[3]), float(cells[4])
                except ValueError:
                    continue
                res[f"{cells[1]}_ids"] = ids
                if math.isfinite(auc):
                    res[f"{cells[1]}_auc"] = auc
        combo = run_dir / f"combo_{ds}.txt"
        if combo.exists():
            m = re.search(r"combo\s+(\d+)\s+([+-][\d.]+)\s*%", combo.read_text())
            if m:
                res["combo_ids"], res["combo_gain_pct"] = float(m.group(1)), float(m.group(2))
        if res:
            out[ds] = res
    return out


# ----------------------------------------------------------------------------- sync


def sync_run(name: str, run_dir: Path, args, state_dir: Path) -> int:
    import trackio

    state_file, state = fts.load_state(state_dir, args.project, name)
    if state.get("run_dir") not in (None, str(run_dir)):
        print(f"[{name}] state belongs to {state['run_dir']}; use another NAME=", file=sys.stderr)
        return 0
    state.update(run_dir=str(run_dir), project=args.project, name=name)
    last_step = state.get("last_step", -1)
    epochs_done, telemetry_done = set(state.get("epochs", [])), set(state.get("telemetry", []))
    heldout_done = state.get("heldout", {})

    epochs = read_rows(run_dir / "train_log.tsv")
    final_step = int(max((r["steps"] or 0 for r in epochs), default=0))
    events = []  # (step, order, kind, item)
    for row in read_rows(run_dir / "steps.tsv"):
        if row.get("step") is not None and row["step"] > last_step:
            events.append((int(row["step"]), 0, "step", row))
    for row in epochs:
        if row.get("epoch") is not None and int(row["epoch"]) not in epochs_done:
            events.append((int(row["steps"] or 0), 1, "epoch", row))
    for epoch, path in fts.telemetry_epochs(run_dir).items():
        if epoch not in telemetry_done:
            step = json.loads(path.read_text()).get("step", 0)
            events.append((int(step), 2, "telemetry", (epoch, path)))
    heldout = {ds: r for ds, r in heldout_results(run_dir).items() if heldout_done.get(ds) != r}
    if heldout:
        events.append((final_step, 3, "heldout", heldout))
    if not events:
        return 0
    events.sort(key=lambda e: (e[0], e[1]))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        trackio.init(project=args.project, name=name, group=args.group, config=run_config(run_dir),
                     resume="allow", space_id=args.space_id, private=True if args.space_id else None)
        try:
            for step, _, what, item in events:
                if what == "step":
                    trackio.log({f"train/{k}": item[k] for k in ("loss", "bce", "listwise", "lr", "steps_per_s")
                                 if item.get(k) is not None} | {"train/epoch": item["epoch"]}, step=step)
                    last_step = max(last_step, step)
                elif what == "epoch":
                    payload = {f"val/{k[4:]}": v for k, v in item.items() if k.startswith("val_") and v is not None}
                    payload |= {f"train/epoch_{k}": item[k] for k in ("loss", "bce", "listwise", "seconds")
                                if item.get(k) is not None}
                    trackio.log(payload | {"train/epoch": item["epoch"]}, step=step)
                    epochs_done.add(int(item["epoch"]))
                elif what == "telemetry":
                    epoch, path = item
                    try:
                        trackio.log(telemetry_payload(path, args), step=step)
                    except (ValueError, KeyError, json.JSONDecodeError) as error:
                        print(f"[{name}] skipped telemetry epoch {epoch}: {error}", file=sys.stderr)
                    telemetry_done.add(epoch)
                else:
                    payload = {f"heldout/{ds}/{k}": v for ds, r in item.items() for k, v in r.items()}
                    keys = ["model_ids", "network_score_ids", "combo_ids", "combo_gain_pct", "model_auc"]
                    payload["heldout/table"] = trackio.Table(
                        columns=["dataset", *keys], data=[[ds, *(r.get(k) for k in keys)] for ds, r in item.items()])
                    trackio.log(payload, step=step)
                    heldout_done.update(item)
        finally:
            trackio.finish()
    for warning in caught:
        print(f"[{name}] warning: {warning.message}", file=sys.stderr)
    if any(fts.is_trackio_loss_warning(w) for w in caught):
        print(f"[{name}] Trackio reported a write problem; will retry", file=sys.stderr)
        return 0
    state.update(last_step=last_step, epochs=sorted(epochs_done), telemetry=sorted(telemetry_done),
                 heldout=heldout_done)
    fts.write_state(state_file, state)
    print(f"[{name}] logged {len(events)} record(s) up to step {max(last_step, final_step)}")
    return len(events)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", help="tracescore train --out dirs, optionally NAME=PATH")
    parser.add_argument("--project", default="redeem-tracescore")
    parser.add_argument("--group", default=None)
    parser.add_argument("--space-id", default=None, help="also sync to this Hugging Face Space")
    parser.add_argument("--state-dir", default=None, help="default <TRACKIO_DIR>/redeem_sync_state")
    parser.add_argument("--images", type=int, default=8, help="example figures per epoch")
    parser.add_argument("--follow", action="store_true")
    parser.add_argument("--interval", type=float, default=60.0)
    parser.add_argument("--serve", type=int, default=None, metavar="PORT",
                        help="also serve the dashboard on 127.0.0.1:PORT (implies --follow)")
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(line_buffering=True)
    from trackio.utils import TRACKIO_DIR

    state_dir = Path(args.state_dir) if args.state_dir else Path(TRACKIO_DIR) / "redeem_sync_state"
    state_dir.mkdir(parents=True, exist_ok=True)
    runs = fts.parse_runs(args.runs)
    if args.serve is not None:
        import trackio

        args.follow = True
        trackio.show(project=args.project, host="127.0.0.1", server_port=args.serve,
                     open_browser=False, block_thread=False)
        print(f"dashboard: http://127.0.0.1:{args.serve}")
    while True:
        for name, run_dir in runs:
            if not run_dir.is_dir():
                print(f"[{name}] missing {run_dir}", file=sys.stderr)
                continue
            try:
                sync_run(name, run_dir, args, state_dir)
            except Exception as error:  # keep following the other runs
                print(f"[{name}] sync failed: {error!r}", file=sys.stderr)
                if not args.follow:
                    raise
        fts.import_inbox()
        if not args.follow:
            return 0
        time.sleep(args.interval)


if __name__ == "__main__":
    os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), f"mpl-{os.getuid()}"))
    sys.exit(main())
