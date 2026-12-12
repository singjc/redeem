#!/usr/bin/env python3
"""Sync ReDeeM foundation training outputs into Trackio dashboards.

Reads a training output directory (the `output_file` of `redeem properties train`):

  training_history.tsv        per-epoch train/validation losses (always written)
  validation_metrics.tsv      per-epoch native-unit Validation metrics (always written)
  validation_metrics_blind.tsv the same metrics with no instrument and no NCE supplied
                              (opt-in `foundation.blind_validation`), logged as blind/*
  training.yaml               resolved training config (logged as run config)
  telemetry/epoch_NNN.json    opt-in telemetry (`foundation.telemetry` in the train config)

and logs each epoch once, at `step=epoch`, to a Trackio project. Runs without telemetry
still get every loss and metric curve, so existing runs can be backfilled.

Per telemetry epoch it adds:
  weights      global and per-module L2 norms, per-module relative L2 change, histograms
  val/*        RT and CCS predicted-vs-target scatters, MS2 cosine by length, and a
               table of observed-vs-predicted MS2 mirror plots for the fixed sample
  embeddings/* PCA of pooled encoder and contrastive peptide embeddings, and a joint PCA
               of paired spectrum/peptide projections (inverse sample)
  inverse/*    sample retrieval top-1/top-5/MRR, NLL, greedy generation rates, a table of
               every inverse case (true peptide, rank, top-k, generated peptide) and a
               table of annotated spectrum plots for the generated cases

Usage (one-shot backfill, then follow until interrupted):

  TRACKIO_DIR=/path/to/trackio python foundation_trackio_sync.py \
      --project redeem-foundation  name1=/path/run1/model  /path/run2/model --follow

View: add `--serve 7860` (dashboard on 127.0.0.1:7860, then `ssh -L 7860:127.0.0.1:7860 host`)
or run `TRACKIO_DIR=... trackio show --project redeem-foundation`. Sync state is kept in
`<TRACKIO_DIR>/redeem_sync_state/`, so reruns only log new epochs.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import re
import sys
import time
import warnings
from pathlib import Path

import numpy as np

PROTON = 1.007276466812
WATER = 18.0105646837
AMMONIA = 17.0265491015
RESIDUE_MASS = {
    "G": 57.02146372057, "A": 71.03711378471, "S": 87.03202840427, "P": 97.05276384885,
    "V": 99.06841391299, "T": 101.04767846841, "C": 103.00918478471, "L": 113.08406397713,
    "I": 113.08406397713, "N": 114.04292744114, "D": 115.02694302383, "Q": 128.05857750527,
    "K": 128.09496301399, "E": 129.04259308797, "M": 131.04048491299, "H": 137.05891185845,
    "F": 147.06841391299, "R": 156.10111102359, "Y": 163.06332853255, "W": 186.07931294986,
    "U": 150.95363508471, "O": 237.14772686284,
}
DEFAULT_CHANNELS = ["b+", "b++", "y+", "y++", "b-H2O", "y-H2O", "b-NH3", "y-NH3"]


# ----------------------------------------------------------------------------- inputs


def read_tsv(path: Path) -> dict[int, dict[str, float | None]]:
    """Epoch-keyed rows of a training TSV. Blank or NA cells become None."""
    rows: dict[int, dict[str, float | None]] = {}
    if not path.exists():
        return rows
    lines = path.read_text().splitlines(keepends=True)
    if not lines:
        return rows
    if not lines[-1].endswith("\n"):
        lines.pop()  # the writer has not finished this row (it may already have every tab)
    if not lines:
        return rows
    header = lines[0].rstrip("\r\n").split("\t")
    for line in lines[1:]:
        cells = line.rstrip("\r\n").split("\t")
        if len(cells) != len(header):
            continue
        row = {}
        for key, cell in zip(header, cells):
            try:
                value = float(cell)
                row[key] = value if math.isfinite(value) else None
            except ValueError:
                row[key] = None
        if row.get("epoch") is not None:
            rows[int(row["epoch"])] = row
    return rows


def telemetry_epochs(run_dir: Path) -> dict[int, Path]:
    found = {}
    for path in (run_dir / "telemetry").glob("epoch_*.json"):
        match = re.fullmatch(r"epoch_(\d+)\.json", path.name)
        if match:
            found[int(match.group(1))] = path
    return found


def blind_validation_enabled(run_dir: Path) -> bool:
    """Whether the run's resolved training config turns on `blind_validation`. Without a readable
    config, the presence of `validation_metrics_blind.tsv` decides (as before)."""
    config = run_config(run_dir)
    if len(config) <= 1:  # only run_dir: no readable training config
        return True
    return any(key.rsplit(".", 1)[-1] == "blind_validation" and value is True
               for key, value in config.items())


def run_config(run_dir: Path) -> dict:
    """Flattened `training.yaml`, or `training_config.json` in packaged models."""
    config = {"run_dir": str(run_dir)}
    try:
        if (run_dir / "training.yaml").exists():
            import yaml

            raw = yaml.safe_load((run_dir / "training.yaml").read_text()) or {}
        elif (run_dir / "training_config.json").exists():
            raw = json.loads((run_dir / "training_config.json").read_text())
        else:
            return config
    except Exception:  # config is informative only
        return config
    flat: dict = {}

    def walk(prefix: str, value):
        if isinstance(value, dict):
            for key, inner in value.items():
                walk(f"{prefix}.{key}" if prefix else str(key), inner)
        elif isinstance(value, (str, int, float, bool)) or value is None:
            flat[prefix] = value
        else:
            flat[prefix] = json.dumps(value)[:500]

    walk("", raw)
    config.update(flat)
    return config


# ----------------------------------------------------------------------------- scalars


HISTORY_KEYS = {
    "train_total": "loss/train_total",
    "train_forward": "loss/train_forward",
    "train_inverse": "loss/train_inverse",
    "train_inverse_ptm_mass": "loss/train_inverse_ptm_mass",
    "train_peptide_contrastive": "loss/train_peptide_contrastive",
    "train_cross_modal_alignment": "loss/train_cross_modal_alignment",
    "validation_total": "loss/val_total",
    "validation_forward": "loss/val_forward",
    "validation_inverse": "loss/val_inverse",
    "validation_inverse_ptm_mass": "loss/val_inverse_ptm_mass",
    "validation_peptide_contrastive": "loss/val_peptide_contrastive",
    "validation_cross_modal_alignment": "loss/val_cross_modal_alignment",
}


def scalar_payload(history: dict | None, validation: dict | None, blind: dict | None = None) -> dict:
    payload = {}
    for key, name in HISTORY_KEYS.items():
        value = (history or {}).get(key)
        if value is not None:
            payload[name] = value
    for prefix, metrics in (("metrics", validation), ("blind", blind)):
        for key, value in (metrics or {}).items():
            if key != "epoch" and value is not None:
                payload[f"{prefix}/{key}"] = value
    return payload


# ----------------------------------------------------------------------------- plotting


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def figure_image(fig, caption: str | None = None):
    import trackio

    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=110, bbox_inches="tight")
    _plt().close(fig)
    buffer.seek(0)
    from PIL import Image as PILImage

    return trackio.Image(PILImage.open(buffer).convert("RGB"), caption=caption)


def interactive(fig_builder, fallback_builder):
    """Plotly HTML (hover shows peptidoforms) when plotly is installed, else a PNG."""
    import trackio

    try:
        import plotly  # noqa: F401
    except ImportError:
        return fallback_builder()
    fig = fig_builder()
    # The dashboard shows HTML in narrow iframes: fill them instead of a fixed size.
    fig.update_layout(autosize=True, margin=dict(l=50, r=20, t=50, b=45), title_font_size=13)
    html = fig.to_html(include_plotlyjs="cdn", full_html=False, default_width="100%",
                       default_height="390px", config={"responsive": True, "displaylogo": False})
    return trackio.Html(html)


def scatter(points, x_key, y_key, color_key, title, x_label, y_label, identity=False):
    rows = [p for p in points if p.get(x_key) is not None and p.get(y_key) is not None]
    if not rows:
        return None
    xs = np.array([r[x_key] for r in rows], dtype=float)
    ys = np.array([r[y_key] for r in rows], dtype=float)
    colors = np.array([r.get(color_key) or 0 for r in rows], dtype=float)
    labels = [r.get("peptidoform", "") for r in rows]

    def plotly_fig():
        import plotly.graph_objects as go

        fig = go.Figure(
            go.Scatter(
                x=xs, y=ys, mode="markers", text=labels,
                marker=dict(color=colors, colorscale="Viridis", showscale=True,
                            colorbar=dict(title=color_key), size=6, opacity=0.75),
                hovertemplate="%{text}<br>x=%{x:.3f}<br>y=%{y:.3f}<extra></extra>",
            )
        )
        if identity:
            low, high = float(min(xs.min(), ys.min())), float(max(xs.max(), ys.max()))
            fig.add_trace(go.Scatter(x=[low, high], y=[low, high], mode="lines",
                                     line=dict(color="gray", dash="dash"), showlegend=False))
        fig.update_layout(title=title, xaxis_title=x_label, yaxis_title=y_label, showlegend=False)
        return fig

    def png():
        plt = _plt()
        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        sc = ax.scatter(xs, ys, c=colors, s=10, alpha=0.75, cmap="viridis")
        fig.colorbar(sc, ax=ax, label=color_key)
        if identity:
            low, high = min(xs.min(), ys.min()), max(xs.max(), ys.max())
            ax.plot([low, high], [low, high], "--", color="gray", lw=1)
        ax.set(title=title, xlabel=x_label, ylabel=y_label)
        return figure_image(fig)

    return interactive(plotly_fig, png)


def pca(matrix: np.ndarray, components: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Projection on the first `components` PCs. Missing PCs (a one-column embedding,
    `contrastive_dim=1`) are zero-padded so callers can always unpack two coordinates."""
    centered = matrix - matrix.mean(axis=0, keepdims=True)
    _, singular, vt = np.linalg.svd(centered, full_matrices=False)
    variance = singular**2
    ratio = variance[:components] / max(variance.sum(), 1e-12)
    coords = centered @ vt[:components].T
    missing = components - coords.shape[1]
    if missing > 0:
        coords = np.pad(coords, ((0, 0), (0, missing)))
        ratio = np.pad(ratio, (0, missing))
    return coords, ratio


def embedding_scatter(matrix, cases, color_key, title):
    matrix = np.asarray(matrix, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] < 3 or not np.isfinite(matrix).all():
        return None
    coords, ratio = pca(matrix)
    points = [
        {"pc1": float(x), "pc2": float(y), color_key: case.get(color_key),
         "peptidoform": case.get("peptidoform", "")}
        for (x, y), case in zip(coords, cases)
    ]
    return scatter(points, "pc1", "pc2", color_key, title,
                   f"PC1 ({ratio[0]:.0%} var)", f"PC2 ({ratio[1]:.0%} var)")


def paired_embedding_scatter(peptides, spectra, cases):
    peptides, spectra = np.asarray(peptides, float), np.asarray(spectra, float)
    if peptides.shape != spectra.shape or peptides.shape[0] < 3:
        return None
    if not (np.isfinite(peptides).all() and np.isfinite(spectra).all()):
        return None
    norm = lambda m: m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-12)
    coords, ratio = pca(np.vstack([norm(peptides), norm(spectra)]))
    n = peptides.shape[0]
    labels = [c.get("peptidoform", "") for c in cases]
    title = "Spectrum vs peptide projections"
    x_label, y_label = f"PC1 ({ratio[0]:.0%} var)", f"PC2 ({ratio[1]:.0%} var)"

    def plotly_fig():
        import plotly.graph_objects as go

        fig = go.Figure()
        xs, ys = [], []
        for i in range(n):
            xs += [coords[i, 0], coords[n + i, 0], None]
            ys += [coords[i, 1], coords[n + i, 1], None]
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color="lightgray", width=1),
                                 hoverinfo="skip", name="pair"))
        fig.add_trace(go.Scatter(x=coords[:n, 0], y=coords[:n, 1], mode="markers", name="peptide",
                                 text=labels, marker=dict(symbol="circle", size=7)))
        fig.add_trace(go.Scatter(x=coords[n:, 0], y=coords[n:, 1], mode="markers", name="spectrum",
                                 text=labels, marker=dict(symbol="x", size=7)))
        fig.update_layout(title=title, xaxis_title=x_label, yaxis_title=y_label,
                          legend=dict(orientation="h", y=-0.2))
        return fig

    def png():
        plt = _plt()
        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        for i in range(n):
            ax.plot([coords[i, 0], coords[n + i, 0]], [coords[i, 1], coords[n + i, 1]],
                    color="lightgray", lw=0.6)
        ax.scatter(coords[:n, 0], coords[:n, 1], s=12, label="peptide")
        ax.scatter(coords[n:, 0], coords[n:, 1], s=12, marker="x", label="spectrum")
        ax.legend()
        ax.set(title=title, xlabel=x_label, ylabel=y_label)
        return figure_image(fig)

    return interactive(plotly_fig, png)


# ----------------------------------------------------------------------------- chemistry


def residue_masses(sequence: str, modifications: list[dict]) -> list[float] | None:
    masses = []
    for residue in sequence:
        if residue not in RESIDUE_MASS:
            return None
        masses.append(RESIDUE_MASS[residue])
    for modification in modifications or []:
        index = modification.get("residue_index", 0)
        if 0 <= index < len(masses) and modification.get("mass_delta") is not None:
            masses[index] += float(modification["mass_delta"])
    return masses


def fragment_ions(sequence: str, modifications: list[dict], max_charge: int = 2):
    """Theoretical b/y ions (with water/ammonia losses at charge 1) as (m/z, label, channel)."""
    masses = residue_masses(sequence, modifications)
    if masses is None or len(masses) < 2:
        return []
    ions = []
    prefix = np.cumsum(masses)
    total = prefix[-1]
    for ordinal in range(1, len(masses)):
        b_neutral = prefix[ordinal - 1]
        y_neutral = total - prefix[len(masses) - ordinal - 1] + WATER
        for kind, neutral in (("b", b_neutral), ("y", y_neutral)):
            for charge in range(1, max_charge + 1):
                ions.append(((neutral + charge * PROTON) / charge, f"{kind}{ordinal}{'+' * charge}",
                             f"{kind}{'+' * charge}"))
            ions.append((neutral - WATER + PROTON, f"{kind}{ordinal}-H2O", f"{kind}-H2O"))
            ions.append((neutral - AMMONIA + PROTON, f"{kind}{ordinal}-NH3", f"{kind}-NH3"))
    return ions


def match_peaks(peaks, ions, tolerance_da):
    """For each observed peak, the label of the nearest theoretical ion within tolerance."""
    if not ions:
        return [None] * len(peaks)
    ion_mz = np.array([ion[0] for ion in ions])
    order = np.argsort(ion_mz)
    ion_mz = ion_mz[order]
    labels = [ions[i][1] for i in order]
    matched = []
    for mz, _ in peaks:
        position = int(np.searchsorted(ion_mz, mz))
        best = None
        for candidate in (position - 1, position):
            if 0 <= candidate < len(ion_mz) and abs(ion_mz[candidate] - mz) <= tolerance_da:
                if best is None or abs(ion_mz[candidate] - mz) < abs(ion_mz[best] - mz):
                    best = candidate
        matched.append(labels[best] if best is not None else None)
    return matched


def ion_label(cleavage: int, channel: int, length: int, channels: list[str]) -> str:
    name = channels[channel] if channel < len(channels) else f"c{channel}"
    kind = name[0]
    ordinal = cleavage + 1 if kind == "b" else length - 1 - cleavage
    return f"{kind}{ordinal}{name[1:]}"


def ms2_mirror(case: dict, channels: list[str]):
    """Observed (top) vs predicted (bottom) fragment intensities for one forward case."""
    observed, predicted = case.get("ms2_observed"), case.get("ms2_predicted")
    if not observed or not predicted:
        return None
    length = case["length"]
    ions = fragment_ions(case["sequence"], case.get("modifications"))
    ion_mz = {label: mz for mz, label, _ in ions}
    obs = {(int(c), int(ch)): float(v) for c, ch, v in observed}
    pred = {(c, ch): float(v) for c, row in enumerate(predicted) for ch, v in enumerate(row)}
    obs_max = max(obs.values()) or 1.0
    pred_max = max(pred.values()) if pred and max(pred.values()) > 0 else 1.0
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    use_mz = bool(ion_mz)
    keys = sorted(set(obs) | {k for k, v in pred.items() if v / pred_max >= 0.02})
    for position, key in enumerate(keys):
        label = ion_label(key[0], key[1], length, channels)
        x = ion_mz.get(label, position) if use_mz else position
        color = "tab:blue" if label.startswith("b") else "tab:red"
        top = obs.get(key, 0.0) / obs_max
        bottom = pred.get(key, 0.0) / pred_max
        ax.vlines(x, 0, top, color=color, lw=1.4)
        ax.vlines(x, 0, -bottom, color=color, lw=1.4, alpha=0.6)
        if top >= 0.25:
            ax.text(x, top + 0.02, label, fontsize=6, ha="center", rotation=90)
    ax.axhline(0, color="black", lw=0.6)
    ax.set_ylim(-1.15, 1.3)
    ax.set_ylabel("observed (top) / predicted (bottom)")
    ax.set_xlabel("m/z" if use_mz else "ion")
    cosine = case.get("ms2_cosine")
    ax.set_title(f"{case['peptidoform']}  z={case.get('charge')}  cos={cosine:.3f}" if cosine is not None
                 else case["peptidoform"], fontsize=8)
    return figure_image(fig)


def inverse_mirror(case: dict, tolerance_da: float):
    """Observed peaks annotated with true-peptide ions (top) vs generated-peptide ions (bottom)."""
    peaks = case.get("peaks") or []
    if not peaks:
        return None, None, None
    true_ions = fragment_ions(case["sequence"], case.get("modifications"))
    generated = case.get("generated_sequence")
    gen_ions = fragment_ions(generated, case.get("generated_modifications")) if generated else []
    true_match = match_peaks(peaks, true_ions, tolerance_da)
    gen_match = match_peaks(peaks, gen_ions, tolerance_da)
    intensity = np.array([p[1] for p in peaks], dtype=float)
    total = intensity.sum() or 1.0
    true_explained = float(sum(i for i, m in zip(intensity, true_match) if m) / total)
    gen_explained = float(sum(i for i, m in zip(intensity, gen_match) if m) / total) if gen_ions else None
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    scale = intensity.max() or 1.0
    for (mz, value), tm, gm in zip(peaks, true_match, gen_match):
        height = value / scale
        ax.vlines(mz, 0, height, color="tab:blue" if tm else "lightgray", lw=1.2)
        if tm and height >= 0.2:
            ax.text(mz, height + 0.02, tm, fontsize=6, ha="center", rotation=90)
        if gen_ions:
            ax.vlines(mz, 0, -height, color="tab:green" if gm else "lightgray", lw=1.2)
    ax.axhline(0, color="black", lw=0.6)
    ax.set_ylim(-1.15 if gen_ions else 0, 1.3)
    ax.set_xlabel("m/z")
    gen_text = f"{case.get('generated')} ({gen_explained:.0%})" if gen_ions else "no generation"
    ax.set_title(f"true {case['peptidoform']} ({true_explained:.0%})  |  generated {gen_text}",
                 fontsize=7)
    return figure_image(fig), true_explained, gen_explained


# ----------------------------------------------------------------------------- telemetry


def fmt_cosine(value) -> float:
    """Rounded cosine for a table cell; NaN only when missing (0.0 is a real score)."""
    return float("nan") if value is None else round(value, 4)


def generated_label(case: dict) -> str:
    if case.get("generated"):
        return case["generated"]
    if case.get("generation_error"):
        return f"failed: {case['generation_error']}"
    return ""


def module_group(name: str, depth: int) -> str:
    return ".".join(name.split(".")[:depth])


def weight_payload(weights: list[dict], previous: list[dict] | None, args) -> dict:
    import trackio

    payload = {}
    groups: dict[str, float] = {}
    for tensor in weights:
        if tensor.get("l2") is not None:
            group = module_group(tensor["name"], args.group_depth)
            groups[group] = groups.get(group, 0.0) + tensor["l2"] ** 2
    payload["weights/global_l2"] = math.sqrt(sum(groups.values()))
    for group, squares in groups.items():
        payload[f"weights_l2/{group}"] = math.sqrt(squares)
    if previous:
        before: dict[str, float] = {}
        for tensor in previous:
            if tensor.get("l2") is not None:
                group = module_group(tensor["name"], args.group_depth)
                before[group] = before.get(group, 0.0) + tensor["l2"] ** 2
        for group, squares in groups.items():
            if before.get(group):
                old = math.sqrt(before[group])
                payload[f"weights_l2_change/{group}"] = abs(math.sqrt(squares) - old) / old
    candidates = [t for t in weights if t.get("numel", 0) >= args.histogram_min_numel
                  and t.get("min") is not None and t.get("max") is not None]
    candidates.sort(key=lambda t: -t["numel"])
    for tensor in candidates[: args.max_histograms]:
        counts = np.asarray(tensor["histogram_counts"], dtype=float)
        low, high = tensor["min"], tensor["max"]
        if high <= low:
            high = low + 1e-12
        edges = np.linspace(low, high, len(counts) + 1)
        payload[f"weights_hist/{tensor['name']}"] = trackio.Histogram(np_histogram=(counts, edges))
    return payload


def forward_payload(data: dict, args) -> dict:
    import trackio

    payload = {}
    cases = data.get("forward") or []
    if not cases:
        return payload
    channels = data.get("ms2_channels") or DEFAULT_CHANNELS
    for case in cases:
        if case.get("rt_target") is not None and case.get("rt_pred") is not None:
            case["rt_abs_error"] = abs(case["rt_pred"] - case["rt_target"])
        if case.get("ccs_target") is not None and case.get("ccs_pred") is not None:
            case["ccs_abs_error"] = abs(case["ccs_pred"] - case["ccs_target"])
    for key, name in (("rt_abs_error", "sample/rt_mae"), ("ccs_abs_error", "sample/ccs_mae")):
        values = [c[key] for c in cases if c.get(key) is not None]
        if values:
            payload[name] = float(np.mean(values))
    cosines = [c["ms2_cosine"] for c in cases if c.get("ms2_cosine") is not None]
    if cosines:
        payload["sample/ms2_cosine_median"] = float(np.median(cosines))
        payload["sample/ms2_cosine_hist"] = trackio.Histogram(cosines, num_bins=40)
    plot = scatter(cases, "rt_target", "rt_pred", "length", "RT: predicted vs target",
                   "target", "predicted", identity=True)
    if plot is not None:
        payload["val/rt_pred_vs_target"] = plot
    plot = scatter(cases, "ccs_target", "ccs_pred", "charge", "CCS: predicted vs target",
                   "target", "predicted", identity=True)
    if plot is not None:
        payload["val/ccs_pred_vs_target"] = plot
    plot = scatter(cases, "length", "ms2_cosine", "charge", "MS2 cosine by peptide length",
                   "length", "cosine")
    if plot is not None:
        payload["val/ms2_cosine_by_length"] = plot
    rows = []
    for case in cases:
        if case.get("ms2_observed") and len(rows) < args.ms2_images:
            image = ms2_mirror(case, channels)
            if image is not None:
                rows.append([case["peptidoform"], case.get("charge") or 0, case["length"],
                             fmt_cosine(case.get("ms2_cosine")), image])
    if rows:
        payload["val/ms2_examples"] = trackio.Table(
            columns=["peptidoform", "charge", "length", "cosine", "mirror"], data=rows)
    embeddings = dict((data.get("forward_embeddings") or {}).get("matrices") or [])
    for name, title in (("encoder", "Encoder embedding"),
                        ("contrastive", "Contrastive projection")):
        matrix = embeddings.get(name)
        if matrix and len(matrix) == len(cases):
            for color in ("rt_target", "length"):
                plot = embedding_scatter(matrix, cases, color, f"{title} by {color.replace('_target', '')}")
                if plot is not None:
                    payload[f"embeddings/{name}_by_{color}"] = plot
    return payload


def inverse_payload(data: dict, args) -> dict:
    import trackio

    payload = {}
    cases = data.get("inverse") or []
    if not cases:
        return payload
    ranks = [c["retrieval_rank"] for c in cases if c.get("retrieval_rank")]
    if ranks:
        ranks_array = np.asarray(ranks, dtype=float)
        payload["inverse/sample_top1"] = float(np.mean(ranks_array == 1))
        payload["inverse/sample_top5"] = float(np.mean(ranks_array <= 5))
        payload["inverse/sample_mrr"] = float(np.mean(1.0 / ranks_array))
        payload["inverse/sample_size"] = len(cases)
        payload["inverse/retrieval_rank_hist"] = trackio.Histogram(ranks, num_bins=min(64, len(cases)))
    nlls = [c["nll"] for c in cases if c.get("nll") is not None]
    if nlls:
        payload["inverse/sample_nll"] = float(np.mean(nlls))
    # A failed decode is reported as generated_exact=False, so it stays in the denominator.
    generated = [c for c in cases if c.get("generated_exact") is not None]
    if generated:
        payload["inverse/generation_exact"] = float(np.mean([bool(c["generated_exact"]) for c in generated]))
        payload["inverse/generation_il_equivalent"] = float(
            np.mean([bool(c.get("generated_il_equivalent")) for c in generated]))
        payload["inverse/generation_failed"] = float(
            np.mean([c.get("generation_error") is not None for c in generated]))
    plot = scatter(cases, "length", "nll", "charge", "Inverse NLL by length", "length", "NLL")
    if plot is not None:
        payload["inverse/nll_by_length"] = plot
    rows = []
    for index, case in enumerate(cases):
        top = "; ".join(f"{c['peptidoform']} ({c['score']:.3f})" for c in case.get("retrieval_top_k") or [])
        rows.append([index, case["peptidoform"], case.get("charge") or 0, case["length"],
                     round(case["nll"], 4) if case.get("nll") is not None else float("nan"),
                     case.get("retrieval_rank") or 0, top, generated_label(case),
                     "" if case.get("generated_exact") is None else str(case["generated_exact"])])
    payload["inverse/cases"] = trackio.Table(
        columns=["case", "true", "charge", "length", "nll", "rank", "top_k", "generated", "exact"],
        data=rows)
    image_rows = []
    for index, case in enumerate(cases):
        if len(image_rows) >= args.inverse_images:
            break
        if case.get("generated_exact") is None:
            continue
        image, true_explained, gen_explained = inverse_mirror(case, args.tolerance_da)
        if image is None:
            continue
        image_rows.append([index, case["peptidoform"], generated_label(case),
                           str(case["generated_exact"]), case.get("retrieval_rank") or 0,
                           round(true_explained, 3),
                           round(gen_explained, 3) if gen_explained is not None else float("nan"),
                           image])
    if image_rows:
        payload["inverse/generation_spectra"] = trackio.Table(
            columns=["case", "true", "generated", "exact", "rank", "true_explained",
                     "generated_explained", "spectrum"], data=image_rows)
    embeddings = dict((data.get("inverse_embeddings") or {}).get("matrices") or [])
    if embeddings.get("peptide") and embeddings.get("spectrum"):
        plot = paired_embedding_scatter(embeddings["peptide"], embeddings["spectrum"], cases)
        if plot is not None:
            payload["embeddings/spectrum_vs_peptide"] = plot
    return payload


def write_projector(data: dict, run_name: str, epoch: int, root: Path) -> None:
    """TensorBoard Embedding Projector files. TensorBoard only discovers nested runs that
    hold an event file, so one is written when `tensorboard` is installed; then
    `tensorboard --logdir root` lists every `<run>/epoch_NNN`. Without it, point
    `--logdir` at a single epoch directory."""
    directory = root / run_name / f"epoch_{epoch:03d}"
    directory.mkdir(parents=True, exist_ok=True)
    register_tensorboard_run(directory)
    blocks = []
    for section, cases_key in (("forward_embeddings", "forward"), ("inverse_embeddings", "inverse")):
        cases = data.get(cases_key) or []
        for name, matrix in (data.get(section) or {}).get("matrices") or []:
            if not matrix or len(matrix) != len(cases):
                continue
            stem = f"{cases_key}_{name}"
            np.savetxt(directory / f"{stem}.tsv", np.asarray(matrix, dtype=float), delimiter="\t", fmt="%.6g")
            with open(directory / f"{stem}_metadata.tsv", "w") as handle:
                handle.write("peptidoform\tlength\tcharge\trt_target\n")
                for case in cases:
                    handle.write(f"{case['peptidoform']}\t{case['length']}\t{case.get('charge')}\t"
                                 f"{case.get('rt_target')}\n")
            blocks.append(
                f'embeddings {{\n  tensor_name: "{stem}"\n  tensor_path: "{stem}.tsv"\n'
                f'  metadata_path: "{stem}_metadata.tsv"\n}}\n')
    (directory / "projector_config.pbtxt").write_text("".join(blocks))


def register_tensorboard_run(directory: Path) -> None:
    if any(directory.glob("events.out.tfevents.*")):
        return
    try:
        from tensorboard.summary.writer.event_file_writer import EventFileWriter
    except ImportError:
        return
    writer = EventFileWriter(str(directory))
    writer.close()


def telemetry_payload(path: Path, previous_path: Path | None, args, run_name: str) -> dict:
    data = json.loads(path.read_text())
    previous = json.loads(previous_path.read_text()).get("weights") if previous_path else None
    payload = {
        "train/learning_rate": data.get("learning_rate"),
        "train/global_update": data.get("global_update"),
        "telemetry/lane_errors": len(data.get("errors") or []),
    }
    for error in data.get("errors") or []:
        print(f"[{run_name}] epoch {data.get('epoch')} telemetry lane error: {error}", file=sys.stderr)
    payload.update(weight_payload(data.get("weights") or [], previous, args))
    payload.update(forward_payload(data, args))
    payload.update(inverse_payload(data, args))
    if args.projector_dir:
        write_projector(data, run_name, data["epoch"], Path(args.projector_dir))
    return {key: value for key, value in payload.items() if value is not None}


# ----------------------------------------------------------------------------- sync


def state_path(state_dir: Path, project: str, name: str) -> Path:
    """Checkpoint file for one (project, run). The readable prefix is lossy, so the
    hash of the structured pair keeps distinct pairs apart (`a__b`/`c` vs `a`/`b__c`)."""
    readable = re.sub(r"[^A-Za-z0-9_.-]+", "_", f"{project}__{name}")[:80]
    digest = hashlib.sha256(json.dumps([project, name]).encode()).hexdigest()[:16]
    return state_dir / f"{readable}__{digest}.json"


def load_state(state_dir: Path, project: str, name: str) -> tuple[Path, dict]:
    state_file = state_path(state_dir, project, name)
    if state_file.exists():
        return state_file, json.loads(state_file.read_text())
    # Checkpoints from before the hashed names. They hold no project, so adopt one only
    # once: it is renamed to the new name.
    legacy = state_dir / (re.sub(r"[^A-Za-z0-9_.-]+", "_", f"{project}__{name}") + ".json")
    if legacy.exists():
        state = json.loads(legacy.read_text())
        state.update(project=project, name=name)
        write_state(state_file, state)
        legacy.unlink()
        return state_file, state
    return state_file, {}


def write_state(state_file: Path, state: dict) -> None:
    """Atomic replace, so an interrupted write keeps the previous checkpoint."""
    partial = state_file.with_name(f"{state_file.name}.{os.getpid()}.partial")
    partial.write_text(json.dumps(state))
    os.replace(partial, state_file)


# Trackio's non-fatal warnings that mean logged records may not have reached storage.
# Others (a skipped metric, no GPU, ...) repeat on every retry, so they must not block.
TRACKIO_LOSS_WARNING = re.compile(
    r"could not be persisted|could be lost|may be dropped|could not flush|"
    r"failed to flush|failed to process metrics|may be buffered locally", re.IGNORECASE)


def is_trackio_loss_warning(warning: warnings.WarningMessage) -> bool:
    return bool(TRACKIO_LOSS_WARNING.search(str(warning.message)))


def sync_run(name: str, run_dir: Path, args, state_dir: Path) -> int:
    import trackio

    state_file, state = load_state(state_dir, args.project, name)
    if state.get("run_dir") not in (None, str(run_dir)):
        print(f"[{name}] state belongs to {state['run_dir']}; use another --name", file=sys.stderr)
        return 0
    state.update(run_dir=str(run_dir), project=args.project, name=name)
    scalars_done = set(state.get("scalars", []))
    telemetry_done = set(state.get("telemetry", []))

    history = read_tsv(run_dir / "training_history.tsv")
    validation = read_tsv(run_dir / "validation_metrics.tsv")
    blind = read_tsv(run_dir / "validation_metrics_blind.tsv")
    telemetry = telemetry_epochs(run_dir)
    # An epoch's history row precedes its validation row and telemetry file; wait for the
    # validation row so a curve is never logged half-filled. Runs from before
    # `validation_metrics.tsv` existed (or packaged models) log their history alone.
    # The blind row (opt-in) follows the validation row; wait for it too while blind validation
    # is on. A stale file from an earlier run segment is ignored once the config turns it off.
    has_validation = (run_dir / "validation_metrics.tsv").exists()
    has_blind = (run_dir / "validation_metrics_blind.tsv").exists() and blind_validation_enabled(run_dir)
    if not has_blind:
        blind = {}
    ready_scalars = sorted(e for e in history
                           if (e in validation or not has_validation)
                           and (e in blind or not has_blind) and e not in scalars_done)
    ready_telemetry = sorted(e for e in telemetry if e not in telemetry_done)
    if not ready_scalars and not ready_telemetry:
        return 0

    # `trackio.log` only queues records for a background sender, and Trackio reports a
    # failed write as a warning rather than an exception. So the checkpoint advances only
    # after `finish()` has flushed the queue without a data-loss warning. Otherwise the
    # epochs are retried next time. A retry can repeat a step that did persist, but an
    # epoch is never lost.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        trackio.init(project=args.project, name=name, group=args.group, config=run_config(run_dir),
                     resume="allow", space_id=args.space_id,
                     private=True if args.space_id else None)
        logged = 0
        try:
            all_telemetry = sorted(telemetry)
            for epoch in sorted(set(ready_scalars) | set(ready_telemetry)):
                if epoch in ready_scalars:
                    trackio.log(scalar_payload(history.get(epoch), validation.get(epoch), blind.get(epoch)),
                                step=epoch)
                    scalars_done.add(epoch)
                if epoch in ready_telemetry:
                    earlier = [e for e in all_telemetry if e < epoch]
                    previous = telemetry[earlier[-1]] if earlier else None
                    try:
                        trackio.log(telemetry_payload(telemetry[epoch], previous, args, name), step=epoch)
                    except (ValueError, KeyError, json.JSONDecodeError) as error:
                        print(f"[{name}] skipped telemetry epoch {epoch}: {error}", file=sys.stderr)
                    telemetry_done.add(epoch)
                logged += 1
        finally:
            trackio.finish()
    for warning in caught:
        print(f"[{name}] warning: {warning.message}", file=sys.stderr)
    if any(is_trackio_loss_warning(warning) for warning in caught):
        print(f"[{name}] Trackio reported a write problem; not advancing the checkpoint, "
              "will retry", file=sys.stderr)
        return 0
    state["scalars"], state["telemetry"] = sorted(scalars_done), sorted(telemetry_done)
    write_state(state_file, state)
    print(f"[{name}] logged {logged} epoch(s): scalars={ready_scalars} telemetry={ready_telemetry}")
    return logged


def import_inbox() -> None:
    """On network filesystems (NFS, GPFS, Lustre) Trackio logs to append-only JSONL
    fragments that only a dashboard imports. Import them here too, so the project
    database is current even when no dashboard is running. Imports are idempotent."""
    try:
        from trackio import fragments

        imported = fragments.import_inbox_dir()
        if imported:
            print(f"imported {imported} record(s) from the trackio inbox")
    except Exception as error:  # the dashboard importer will retry
        print(f"trackio inbox import failed: {error!r}", file=sys.stderr)


def parse_runs(values: list[str]) -> list[tuple[str, Path]]:
    runs = []
    for value in values:
        name, _, path = value.rpartition("=") if "=" in value else ("", "", value)
        run_dir = Path(path).resolve()
        if not name:
            # `.../run_<variant>_<job>/model` -> `run_<variant>_<job>`
            name = run_dir.parent.name if run_dir.name == "model" else run_dir.name
        runs.append((name, run_dir))
    names = [n for n, _ in runs]
    duplicates = {n for n in names if names.count(n) > 1}
    if duplicates:
        raise SystemExit(f"duplicate run names {sorted(duplicates)}; use NAME=PATH")
    return runs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", help="training output dirs, optionally NAME=PATH")
    parser.add_argument("--project", default="redeem-foundation")
    parser.add_argument("--group", default=None, help="Trackio run group (e.g. an experiment)")
    parser.add_argument("--trackio-dir", default=None, help="overrides TRACKIO_DIR")
    parser.add_argument("--space-id", default=None, help="also sync to this Hugging Face Space")
    parser.add_argument("--state-dir", default=None, help="default <TRACKIO_DIR>/redeem_sync_state")
    parser.add_argument("--follow", action="store_true", help="keep polling for new epochs")
    parser.add_argument("--interval", type=float, default=120.0, help="poll seconds with --follow")
    parser.add_argument("--ms2-images", type=int, default=12)
    parser.add_argument("--inverse-images", type=int, default=16)
    parser.add_argument("--max-histograms", type=int, default=32)
    parser.add_argument("--histogram-min-numel", type=int, default=4096)
    parser.add_argument("--group-depth", type=int, default=2, help="name components per weight group")
    parser.add_argument("--tolerance-da", type=float, default=0.05, help="peak annotation tolerance")
    parser.add_argument("--projector-dir", default=None, help="also write TensorBoard projector files")
    parser.add_argument("--serve", type=int, default=None, metavar="PORT",
                        help="also serve the dashboard on 127.0.0.1:PORT (implies --follow)")
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(line_buffering=True)  # progress is visible under nohup/tmux logs

    if args.trackio_dir:
        already = sys.modules.get("trackio.utils")
        if already is not None and Path(already.TRACKIO_DIR).resolve() != Path(args.trackio_dir).resolve():
            raise SystemExit("trackio was imported before --trackio-dir was applied; set TRACKIO_DIR instead")
        os.environ["TRACKIO_DIR"] = args.trackio_dir
    from trackio.utils import TRACKIO_DIR  # trackio reads TRACKIO_DIR once, at import

    root = Path(TRACKIO_DIR)
    state_dir = Path(args.state_dir) if args.state_dir else root / "redeem_sync_state"
    state_dir.mkdir(parents=True, exist_ok=True)
    runs = parse_runs(args.runs)
    if args.serve is not None:
        import trackio

        args.follow = True
        trackio.show(project=args.project, host="127.0.0.1", server_port=args.serve,
                     open_browser=False, block_thread=False)
        print(f"dashboard: http://127.0.0.1:{args.serve}  (tunnel: ssh -L {args.serve}:127.0.0.1:{args.serve} <host>)")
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
        import_inbox()
        if not args.follow:
            return 0
        time.sleep(args.interval)


if __name__ == "__main__":
    sys.exit(main())
