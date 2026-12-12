#!/usr/bin/env python3
"""Instrument embedding probe analysis (output of foundation_embed).

usage: embed_analyze.py EMBED_OUT_DIR REPORT_DIR [LABEL...]

Per checkpoint:
- t-SNE of the shared peptide embedding and the MS2 task token, colored by instrument class,
  instrument, dataset family, charge and length (natural instrument).
- Separability: linear probe / kNN instrument-class accuracy, random split vs dataset-family
  grouped split (does the embedding know the instrument beyond "which dataset"?), against a
  peptide-composition baseline, for natural and instrument-forced-to-unknown embeddings.
- Instrument swap: how much embeddings and predictions move when only the instrument changes,
  and whether the record's own instrument gives the best MS2 cosine to the observed spectrum.
- Instrument embedding tables: cosine similarity heatmaps.
"""
import os
import re
import sys
from collections import Counter

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl-embed")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 20261210
AA = "ACDEFGHIKLMNPQRSTVWY"


def family(source):
    m = re.match(r"^(v4_pxd\d+)", source)
    if m:
        return m.group(1)
    return re.sub(r"_(rt|ms2|ccs)_[0-9a-f]{16}$", "", source)


def instrument_class(name):
    n = str(name).lower()
    if n in ("na", "unknown", "", "nan", "instrument"):
        return "unknown"
    if "timstof" in n:
        return "timsTOF"
    if "astral" in n:
        return "Orbitrap Astral"
    if "sciex" in n or "tripletof" in n:
        return "SCIEX TOF"
    if any(k in n for k in ("orbitrap", "exactive", "exploris", "lumos", "ascend")):
        return "Orbitrap"
    return "other"


def load(out, label):
    rows = pd.read_csv(f"{out}/{label}_rows.tsv", sep="\t", keep_default_na=False)
    rows["family"] = rows["source"].map(family)
    rows["iclass"] = rows["instrument"].map(instrument_class)
    dims = pd.read_csv(f"{out}/{label}_dims.tsv", sep="\t")
    mats = {}
    for _, d in dims.iterrows():
        m = np.fromfile(f"{out}/{label}_{d['mode']}_{d['kind']}.f32", dtype="<f4")
        mats[(d["mode"], d["kind"])] = m.reshape(int(d["rows"]), int(d["dim"]))
    return rows, mats


def composition(rows, corpus_seq=None):
    # Peptide-only baseline: length, charge, n_mods. Sequence is not in rows.tsv, so the
    # composition baseline uses these scalar descriptors.
    x = np.c_[
        rows["length"].astype(float),
        pd.to_numeric(rows["charge"], errors="coerce").fillna(0).astype(float),
        rows["n_mods"].astype(float),
    ]
    return x


def probe(x, y, groups):
    """Linear probe and kNN accuracy: stratified random 5-fold and family-grouped 5-fold."""
    out = {}
    # PCA(64) keeps the probe fast on 320-d embeddings; low-dim baselines pass through.
    k = min(64, x.shape[1])
    lr = make_pipeline(StandardScaler(), PCA(k, random_state=SEED), LogisticRegression(max_iter=1000, C=0.5))
    knn = make_pipeline(StandardScaler(), PCA(k, random_state=SEED), KNeighborsClassifier(n_neighbors=15))
    strat = StratifiedKFold(5, shuffle=True, random_state=SEED)
    gk = GroupKFold(5)
    for name, model in (("linear", lr), ("knn15", knn)):
        out[f"{name}_random"] = cross_val_score(model, x, y, cv=strat, n_jobs=5).mean()
        out[f"{name}_grouped"] = cross_val_score(model, x, y, cv=gk, groups=groups, n_jobs=5).mean()
    return out


def cos_rows(a, b):
    a = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-12)
    b = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-12)
    return (a * b).sum(1)


def palette(values, top=12):
    counts = Counter(values)
    keep = [v for v, _ in counts.most_common(top)]
    mapped = [v if v in keep else "other" for v in values]
    cats = keep + (["other"] if "other" in mapped and "other" not in keep else [])
    cmap = plt.get_cmap("tab20")
    colors = {c: cmap(i % 20) for i, c in enumerate(cats)}
    return mapped, colors, cats


def scatter_panels(xy, rows, title, path):
    fig, axes = plt.subplots(2, 3, figsize=(21, 13))
    specs = [
        ("iclass", "instrument class", 8),
        ("instrument", "instrument (record)", 14),
        ("family", "dataset family (top 14)", 14),
        ("charge", "precursor charge", 8),
        ("tasks", "cohort task", 8),
    ]
    for ax, (col, name, top) in zip(axes.flat, specs):
        mapped, colors, cats = palette(rows[col].astype(str).tolist(), top)
        mapped = np.array(mapped)
        for c in cats:
            m = mapped == c
            ax.scatter(xy[m, 0], xy[m, 1], s=3, alpha=0.6, color=colors[c], label=f"{c} ({m.sum()})")
        ax.set_title(name)
        ax.legend(markerscale=4, fontsize=7, loc="best", framealpha=0.6)
        ax.set_xticks([])
        ax.set_yticks([])
    ax = axes.flat[5]
    sc = ax.scatter(xy[:, 0], xy[:, 1], s=3, alpha=0.6, c=rows["length"].astype(float), cmap="viridis")
    fig.colorbar(sc, ax=ax)
    ax.set_title("peptide length")
    ax.set_xticks([])
    ax.set_yticks([])
    fig.suptitle(title, fontsize=14)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def tsne(x):
    z = PCA(min(50, x.shape[1], x.shape[0]), random_state=SEED).fit_transform(StandardScaler().fit_transform(x))
    return TSNE(2, init="pca", perplexity=40, random_state=SEED).fit_transform(z)


def table_heatmaps(out, label, report_dir):
    path = f"{out}/{label}_instrument_tables.tsv"
    t = pd.read_csv(path, sep="\t", keep_default_na=False)
    lines = []
    for table, g in t.groupby("table"):
        g = g[g["name"] != "(unused)"]
        v = np.array([[float(x) for x in s.split(",")] for s in g["values"]])
        vn = v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-12)
        sim = vn @ vn.T
        names = [f"{i}:{n}" for i, n in zip(g["id"], g["name"])]
        fig, ax = plt.subplots(figsize=(9, 8))
        im = ax.imshow(sim, cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_xticks(range(len(names)))
        ax.set_yticks(range(len(names)))
        ax.set_xticklabels(names, rotation=90, fontsize=7)
        ax.set_yticklabels(names, fontsize=7)
        fig.colorbar(im)
        ax.set_title(f"{label}: {table} cosine")
        fig.tight_layout()
        safe = table.replace(".", "_")
        fig.savefig(f"{report_dir}/{label}_table_{safe}.png", dpi=110)
        plt.close(fig)
        cls = [instrument_class(n) for n in g["name"]]
        same, diff = [], []
        for i in range(len(cls)):
            for j in range(i + 1, len(cls)):
                if "unknown" in (cls[i], cls[j]):
                    continue
                (same if cls[i] == cls[j] else diff).append(sim[i, j])
        lines.append(
            f"| {table} | {len(names)} | {np.mean(same):.3f} | {np.mean(diff):.3f} | {np.linalg.norm(v, axis=1).mean():.2f} |"
        )
    return lines


def swap_analysis(out, label, rows):
    s = pd.read_csv(f"{out}/{label}_swap.tsv", sep="\t", na_values=["NA"])
    res = {}
    # Embedding movement under instrument swap (excluding the natural id itself).
    moved = s[s["swap_id"] != s["natural_id"]]
    res["peptide_cos_swap_median"] = moved["peptide_vs_natural_cosine"].median()
    res["ms2tok_cos_swap_median"] = moved["ms2_token_vs_natural_cosine"].median()
    res["ms2pred_cos_swap_median"] = moved["ms2_vs_natural_cosine"].median()
    res["ms2pred_cos_swap_p05"] = moved["ms2_vs_natural_cosine"].quantile(0.05)
    # Functional: MS2 cosine to the observed spectrum, own instrument vs others.
    m = s[(s["task"] == "ms2") & s["ms2_obs_cosine"].notna()]
    fn = []
    for (row), g in m.groupby("row"):
        nat = g.loc[g["swap_id"] == g["natural_id"], "ms2_obs_cosine"]
        unk = g.loc[g["swap_id"] == 0, "ms2_obs_cosine"]
        oth = g.loc[(g["swap_id"] != g["natural_id"]) & (g["swap_id"] != 0), "ms2_obs_cosine"]
        if nat.empty:
            continue
        fn.append(
            dict(
                row=row,
                natural_id=int(g["natural_id"].iloc[0]),
                natural=nat.iloc[0],
                unknown=unk.iloc[0] if not unk.empty else np.nan,
                others_mean=oth.mean(),
                best=g["ms2_obs_cosine"].max(),
                natural_is_best=nat.iloc[0] >= g["ms2_obs_cosine"].max() - 1e-9,
                spread=g["ms2_obs_cosine"].max() - g["ms2_obs_cosine"].min(),
            )
        )
    fn = pd.DataFrame(fn)
    fn = fn.merge(rows[["row", "instrument", "iclass"]], on="row", how="left")
    ccs = s[(s["task"] == "ccs") & s["ccs_pred"].notna()].groupby("row")["ccs_pred"]
    rt = s[(s["task"] == "rt") & s["rt_pred"].notna()].groupby("row")["rt_pred"]
    res["ccs_swap_range_median"] = (ccs.max() - ccs.min()).median()
    res["ccs_swap_range_p95"] = (ccs.max() - ccs.min()).quantile(0.95)
    res["rt_swap_range_median"] = (rt.max() - rt.min()).median()
    res["rt_swap_range_p95"] = (rt.max() - rt.min()).quantile(0.95)
    return res, fn


def main():
    out, report_dir = sys.argv[1], sys.argv[2]
    labels = sys.argv[3:] or sorted(
        {f[: -len("_rows.tsv")] for f in os.listdir(out) if f.endswith("_rows.tsv")}
    )
    os.makedirs(report_dir, exist_ok=True)
    md = ["# Instrument embedding probe", ""]
    md += [
        "Cohort: scorecard 50879311 Validation cohort (family-stratified, <=120 per family and task).",
        "`natural` = record's own instrument (mapped by name to the checkpoint vocabulary);",
        "`unknown` = instrument forced to id 0. Grouped CV holds out whole dataset families.",
        "",
    ]
    for label in labels:
        rows, mats = load(out, label)
        n = len(rows)
        md += [f"## {label}", "", f"Records: {n}. Instrument classes: " + ", ".join(
            f"{k} {v}" for k, v in rows["iclass"].value_counts().items()
        ), ""]
        mapped = rows["model_instrument_id"].eq(0) & ~rows["iclass"].eq("unknown")
        md.append(
            f"Records whose instrument is not in this checkpoint's vocabulary (fed as unknown): "
            f"{int(mapped.sum())} ({', '.join(sorted(set(rows.loc[mapped, 'instrument'])))})"
        )
        md.append("")

        # Separability on records with a known instrument class.
        known = ~rows["iclass"].isin(["unknown", "other"])
        y = rows.loc[known, "iclass"].values
        groups = rows.loc[known, "family"].values
        maj = Counter(y).most_common(1)[0][1] / len(y)
        md += [
            f"Instrument-class probe on {known.sum()} records with a known instrument "
            f"({len(set(groups))} families; majority-class rate {maj:.3f}).",
            "",
            "| features | linear random | linear family-held-out | kNN random | kNN family-held-out | silhouette |",
            "|---|---|---|---|---|---|",
        ]
        base = composition(rows)[known.values]
        p = probe(base, y, groups)
        md.append(
            f"| baseline: length, charge, n_mods | {p['linear_random']:.3f} | {p['linear_grouped']:.3f} | {p['knn15_random']:.3f} | {p['knn15_grouped']:.3f} | - |"
        )
        for (mode, kind) in sorted(mats):
            x = mats[(mode, kind)][known.values]
            p = probe(x, y, groups)
            sil = silhouette_score(x, y, metric="cosine", sample_size=min(4000, len(y)), random_state=SEED)
            print(f"{label} probe {kind} {mode}", flush=True)
            md.append(
                f"| {kind} ({mode}) | {p['linear_random']:.3f} | {p['linear_grouped']:.3f} | {p['knn15_random']:.3f} | {p['knn15_grouped']:.3f} | {sil:.3f} |"
            )
        md.append("")

        # Natural vs unknown movement.
        md += ["| embedding | median cos(natural, unknown) | p05 |", "|---|---|---|"]
        for kind in ("peptide", "rt", "ccs", "ms2"):
            if ("natural", kind) in mats:
                c = cos_rows(mats[("natural", kind)], mats[("unknown", kind)])
                has = rows["model_instrument_id"].values > 0
                md.append(f"| {kind} | {np.median(c[has]):.4f} | {np.quantile(c[has], 0.05):.4f} |")
        # Reference: cosine between different peptides.
        rng = np.random.default_rng(SEED)
        a, b = rng.integers(0, n, 3000), rng.integers(0, n, 3000)
        ref = cos_rows(mats[("natural", "peptide")][a], mats[("natural", "peptide")][b])
        md += ["", f"Reference: median cosine between random different records' peptide embeddings = {np.median(ref):.4f}.", ""]

        # t-SNE plots.
        for kind in ("peptide", "ms2"):
            if ("natural", kind) not in mats:
                continue
            xy = tsne(mats[("natural", kind)])
            scatter_panels(xy, rows, f"{label}: {kind} embedding (natural instrument), t-SNE", f"{report_dir}/{label}_tsne_{kind}.png")
            md.append(f"![{label} {kind}]({label}_tsne_{kind}.png)")
        if ("unknown", "peptide") in mats:
            xy = tsne(mats[("unknown", "peptide")])
            scatter_panels(xy, rows, f"{label}: peptide embedding with instrument forced to unknown, t-SNE", f"{report_dir}/{label}_tsne_peptide_unknown.png")
            md.append(f"![{label} peptide unknown]({label}_tsne_peptide_unknown.png)")
        md.append("")

        # Swap.
        res, fn = swap_analysis(out, label, rows)
        md += [
            "Instrument swap (same record, every instrument id of the vocabulary):",
            "",
            f"- peptide embedding cosine to natural: median {res['peptide_cos_swap_median']:.4f}; MS2 token {res['ms2tok_cos_swap_median']:.4f}",
            f"- predicted MS2 cosine to the natural-instrument prediction: median {res['ms2pred_cos_swap_median']:.4f}, 5th percentile {res['ms2pred_cos_swap_p05']:.4f}",
            f"- CCS prediction range across instruments: median {res['ccs_swap_range_median']:.2f}, p95 {res['ccs_swap_range_p95']:.2f} (A^2)",
            f"- RT prediction range across instruments: median {res['rt_swap_range_median']:.3f}, p95 {res['rt_swap_range_p95']:.3f} (harmonized units)",
            "",
        ]
        if not fn.empty:
            md += [
                "MS2 cosine to the observed spectrum by instrument token (records with a known model instrument):",
                "",
                "| record instrument class | n | own instrument | unknown token | mean other instruments | best token | own is best | spread |",
                "|---|---|---|---|---|---|---|---|",
            ]
            kn = fn[fn["natural_id"] > 0]
            for cls, g in list(kn.groupby("iclass")) + [("all", kn)]:
                md.append(
                    f"| {cls} | {len(g)} | {g['natural'].median():.4f} | {g['unknown'].median():.4f} | {g['others_mean'].median():.4f} | {g['best'].median():.4f} | {g['natural_is_best'].mean():.2f} | {g['spread'].median():.4f} |"
                )
            md.append("")
            fn.to_csv(f"{report_dir}/{label}_swap_ms2.tsv", sep="\t", index=False)

        md += [
            "Instrument embedding tables (mean cosine between rows of the same vs different instrument class):",
            "",
            "| table | rows | same class | different class | mean row norm |",
            "|---|---|---|---|---|",
        ]
        md += table_heatmaps(out, label, report_dir)
        md.append("")
        print(f"{label} done", flush=True)

    with open(f"{report_dir}/report.md", "w") as f:
        f.write("\n".join(md) + "\n")
    print("EMBED_ANALYZE=COMPLETE")


if __name__ == "__main__":
    main()
