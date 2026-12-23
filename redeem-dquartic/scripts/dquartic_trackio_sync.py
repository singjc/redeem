#!/usr/bin/env python3
"""Sync dquartic training runs (`dquartic train --out DIR`) into Trackio dashboards.

Reads, per run directory:
  steps.tsv            training loss / lr / throughput every --log-every steps  -> train/*
  metrics.tsv          per-epoch validation metrics vs the raw and elution-match baselines -> val/*
  telemetry/epoch_NNN.json  fixed validation deconvolution examples           -> deconv/*

Each deconvolution example becomes one figure (the original dquartic logged the same
panels to W&B): MS1 peak map with the own isolation window, the wide-window MS2 input,
the target (own-window) MS2, the predicted MS2, a target-vs-predicted mirror spectrum and
XICs of the precursor against the strongest predicted fragments. Everything is logged at the
global training step. Usage (Codon, shared Trackio dir of the foundation dashboards):

  TRACKIO_DIR=/nfs/research/juan/singj/foundation_trackio_20261209/trackio \\
    venv/bin/python dquartic_trackio_sync.py runs/train_123 baseline=runs/train_100 --follow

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


# `train-joint` writes no steps.tsv; its progress lines go to the Slurm log instead:
#   epoch 1 step 100/3000: loss 2.4094, 0.51 steps/s, 0% waiting for data
LOG_STEP = re.compile(r"^epoch (\d+) step (\d+)/\d+: loss ([-+0-9.eEnNaA]+), ([0-9.]+) steps/s, ([0-9.]+)% waiting")


def slurm_log(run_dir: Path) -> Path | None:
    """`runs/train_joint_<job>` -> `logs/train_joint.<job>.out` (codon_train_joint.sbatch)."""
    prefix, _, job = run_dir.name.rpartition("_")
    if not job.isdigit() or not prefix:
        return None
    path = run_dir.parent.parent / "logs" / f"{prefix}.{job}.out"
    return path if path.exists() else None


def log_steps(path: Path | None) -> list[dict]:
    """Step rows parsed from a Slurm log, shaped like steps.tsv rows."""
    if path is None:
        return []
    rows = []
    with path.open(errors="replace") as handle:
        for line in handle:
            m = LOG_STEP.match(line)
            if m and line.endswith("\n"):
                loss = float(m[3])
                rows.append({"epoch": float(m[1]), "step": float(m[2]),
                             "loss": loss if math.isfinite(loss) else None,
                             "steps_per_s": float(m[4]), "data_wait": float(m[5]) / 100})
    return rows


def run_config(run_dir: Path) -> dict:
    config = {}
    for name, prefix in (("config.json", "model"), ("train_args.json", "train")):
        path = run_dir / name
        if path.exists():
            config.update({f"{prefix}.{k}": v for k, v in json.loads(path.read_text()).items()})
    return config


# ----------------------------------------------------------------------------- examples


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    d = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(a @ b) / d if d > 0 else 0.0


def example_arrays(ex: dict) -> dict:
    ms2 = np.asarray(ex["ms2"], dtype=float).reshape(len(ex["ms2_mz"]), -1)
    t = ms2.shape[1] if ms2.size else len(ex["rt"])
    return {
        "rt": np.asarray(ex["rt"], dtype=float),
        "ms1_mz": np.asarray(ex["ms1_mz"], dtype=float),
        "ms1": np.asarray(ex["ms1"], dtype=float).reshape(len(ex["ms1_mz"]), t),
        "ms1_own": np.asarray(ex["ms1_own"], dtype=bool),
        "ms2_mz": np.asarray(ex["ms2_mz"], dtype=float),
        "ms2": ms2,
        "target": np.asarray(ex["target"], dtype=float).reshape(ms2.shape),
        "pred": np.asarray(ex["pred"], dtype=float).reshape(ms2.shape),
    }


def example_scores(a: dict) -> dict:
    own, pred, raw = (a["ms2"] * a["target"]).sum(1), (a["ms2"] * a["pred"]).sum(1), a["ms2"].sum(1)
    total = max(float(a["ms2"].sum()), 1e-12)
    return {
        "cosine": cosine(pred, own),
        "cosine_raw": cosine(raw, own),
        "own_share": float(own.sum()) / total,
        "misassigned": float((a["ms2"] * np.abs(a["pred"] - a["target"])).sum()) / total,
    }


def peak_map(ax, rt, mz, intensity, title, band=None, line=None):
    t, m = np.meshgrid(rt, mz)
    keep = intensity > 0
    if keep.any():
        order = np.argsort(intensity[keep])  # strongest on top
        sc = ax.scatter(t[keep][order], m[keep][order], c=np.log10(1 + intensity[keep][order]),
                        s=6, cmap="viridis", linewidths=0)
        ax.figure.colorbar(sc, ax=ax, pad=0.01, label="log10(1+I)")
    if band is not None:
        ax.axhspan(*band, color="tab:red", alpha=0.12, lw=0)
    if line is not None:
        ax.axhline(line, color="tab:red", lw=0.6, ls="--")
    ax.set(title=title, xlabel="RT (s)", ylabel="m/z")


def example_figure(ex: dict, a: dict, s: dict, epoch: int):
    plt = fts._plt()
    fig, axes = plt.subplots(2, 3, figsize=(16, 8.5))
    own_band = (ex["own_lo"], ex["own_hi"])
    peak_map(axes[0, 0], a["rt"], a["ms1_mz"], a["ms1"], "MS1 (red: own isolation window)",
             band=own_band, line=ex["mz"])
    peak_map(axes[0, 1], a["rt"], a["ms2_mz"], a["ms2"],
             f"MS2 input, {ex['lo']:.1f}-{ex['hi']:.1f} m/z ({ex['hi'] - ex['lo']:.0f} Th)")
    peak_map(axes[0, 2], a["rt"], a["ms2_mz"], a["ms2"] * a["target"], "MS2 target (own window share)")
    peak_map(axes[1, 0], a["rt"], a["ms2_mz"], a["ms2"] * a["pred"], "MS2 predicted (input x share)")

    ax = axes[1, 1]
    own, pred, raw = (a["ms2"] * a["target"]).sum(1), (a["ms2"] * a["pred"]).sum(1), a["ms2"].sum(1)
    scale = max(own.max(initial=0), pred.max(initial=0), 1e-12)
    ax.vlines(a["ms2_mz"], 0, raw / scale, color="0.8", lw=0.8, label="input")
    ax.vlines(a["ms2_mz"], 0, own / scale, color="tab:blue", lw=1, label="target")
    ax.vlines(a["ms2_mz"], 0, -pred / scale, color="tab:orange", lw=1, label="predicted")
    lib = np.asarray(ex.get("lib", []), dtype=float)
    if lib.size and lib.any():
        hit = lib > 0
        ax.scatter(a["ms2_mz"][hit], lib[hit] * own.max(initial=0) / scale, marker="v", s=14,
                   color="tab:green", zorder=3, label="library (predicted)")
    ax.axhline(0, color="k", lw=0.5)
    ax.set(ylim=(-1.05, 1.05), xlabel="m/z", ylabel="relative intensity",
           title=f"Mirror: cosine {s['cosine']:.3f} (raw {s['cosine_raw']:.3f})")
    ax.legend(loc="upper right", fontsize=8)

    ax = axes[1, 2]
    own_xic = a["ms1"][a["ms1_own"]].sum(0) if a["ms1_own"].any() else np.zeros_like(a["rt"])
    if own_xic.max(initial=0) > 0:
        ax.plot(a["rt"], own_xic / own_xic.max(), color="k", lw=2, label="MS1 own window")
    pred_ms2 = a["ms2"] * a["pred"]
    for k in np.argsort(pred_ms2.sum(1))[::-1][:6]:
        xic = pred_ms2[k]
        if xic.max() > 0:
            ax.plot(a["rt"], xic / xic.max(), lw=1, label=f"{a['ms2_mz'][k]:.2f}")
    ax.axvline(ex["rt"][len(ex["rt"]) // 2], color="0.6", lw=0.5, ls=":")
    ax.set(xlabel="RT (s)", ylabel="relative intensity", title="XIC: own MS1 vs top predicted fragments")
    ax.legend(fontsize=7, ncol=2)

    fig.suptitle(f"epoch {epoch}: {ex['precursor_id']}  m/z {ex['mz']:.4f}  z={ex['charge']}  "
                 f"own share {s['own_share']:.0%}, misassigned {s['misassigned']:.0%}", fontsize=11)
    fig.tight_layout()
    return fts.figure_image(fig, caption=f"{ex['precursor_id']} (epoch {epoch})")


def telemetry_payload(path: Path, args) -> dict:
    import trackio

    data = json.loads(path.read_text())
    if data.get("schema") != "redeem.dquartic.telemetry/v1":
        raise ValueError(f"unknown schema {data.get('schema')}")
    payload, rows, cosines = {}, [], []
    for i, ex in enumerate(data["examples"]):
        a = example_arrays(ex)
        s = example_scores(a)
        cosines.append(s["cosine"])
        rows.append([ex["precursor_id"], round(ex["mz"], 4), ex["charge"], round(ex["hi"] - ex["lo"], 1),
                     round(s["own_share"], 3), round(s["cosine"], 3), round(s["cosine_raw"], 3),
                     round(s["misassigned"], 3)])
        if i < args.images:
            payload[f"deconv/example_{i:02d}"] = example_figure(ex, a, s, data["epoch"])
    if rows:
        payload["deconv/examples"] = trackio.Table(
            columns=["precursor", "mz", "z", "width_th", "own_share", "cosine", "cosine_raw", "misassigned"],
            data=rows)
        payload["deconv/cosine_mean"] = float(np.mean(cosines))
    return payload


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

    events = []  # (step, order, kind, item)
    steps = read_rows(run_dir / "steps.tsv") or log_steps(slurm_log(run_dir))
    for row in steps:
        if row.get("step") is not None and row["step"] > last_step:
            events.append((int(row["step"]), 0, "step", row))
    for row in read_rows(run_dir / "metrics.tsv"):
        if row.get("epoch") is not None and int(row["epoch"]) not in epochs_done:
            events.append((int(row["step"] or 0), 1, "epoch", row))
    for epoch, path in fts.telemetry_epochs(run_dir).items():
        if epoch not in telemetry_done:
            step = json.loads(path.read_text()).get("step", 0)
            events.append((int(step), 2, "telemetry", (epoch, path)))
    if not events:
        return 0
    events.sort(key=lambda e: (e[0], e[1]))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        trackio.init(project=args.project, name=name, group=args.group, config=run_config(run_dir),
                     resume="allow", space_id=args.space_id, private=True if args.space_id else None)
        try:
            for step, _, kind, item in events:
                if kind == "step":
                    trackio.log({f"train/{k}": item[k] for k in ("loss", "lr", "steps_per_s", "data_wait")
                                 if item.get(k) is not None} | {"train/epoch": item["epoch"]}, step=step)
                    last_step = max(last_step, step)
                elif kind == "epoch":
                    payload = {f"val/{k}": v for k, v in item.items()
                               if k not in ("epoch", "step", "seconds", "train_loss") and v is not None}
                    if item.get("train_loss") is not None:
                        payload["train/epoch_loss"] = item["train_loss"]
                    trackio.log(payload | {"train/epoch": item["epoch"]}, step=step)
                    epochs_done.add(int(item["epoch"]))
                else:
                    epoch, path = item
                    try:
                        trackio.log(telemetry_payload(path, args), step=step)
                    except (ValueError, KeyError, json.JSONDecodeError) as error:
                        print(f"[{name}] skipped telemetry epoch {epoch}: {error}", file=sys.stderr)
                    telemetry_done.add(epoch)
        finally:
            trackio.finish()
    for warning in caught:
        print(f"[{name}] warning: {warning.message}", file=sys.stderr)
    if any(fts.is_trackio_loss_warning(w) for w in caught):
        print(f"[{name}] Trackio reported a write problem; will retry", file=sys.stderr)
        return 0
    state.update(last_step=last_step, epochs=sorted(epochs_done), telemetry=sorted(telemetry_done))
    fts.write_state(state_file, state)
    print(f"[{name}] logged {len(events)} record(s) up to step {last_step}")
    return len(events)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", help="dquartic train --out dirs, optionally NAME=PATH")
    parser.add_argument("--project", default="redeem-dquartic")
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
