#!/usr/bin/env python3
"""Instrument embedding probe analysis (output of foundation_embed).

usage: embed_analyze.py EMBED_OUT_DIR REPORT_DIR [LABEL...]
         [--holdout PXD1+PXD2] [--vocab instrument_context_vocab.tsv] [--kinds peptide,ms2,ccs]
         [--cohort-note TEXT]

Per checkpoint:
- t-SNE (and UMAP when umap-learn is installed) of the shared peptide embedding and the task
  tokens, with the record's own context (`natural`) and with peptide + charge only (`blind`),
  colored by instrument class, instrument model, activation, NCE, dataset, held-out vs seen
  dataset, charge, task and length.
- Dataset clustering: how much more often a record's nearest neighbours come from its own
  dataset than chance, for datasets seen in training vs datasets held out of training.
- Separability: linear probe / kNN instrument-class accuracy, random split vs dataset-family
  grouped split (does the embedding know the instrument beyond "which dataset"?), against a
  peptide-composition baseline, for natural and instrument-forced-to-unknown embeddings.
- Instrument swap: how much embeddings and predictions move when only the instrument changes,
  and whether the record's own instrument gives the best MS2 cosine to the observed spectrum.
- Instrument embedding tables: cosine similarity heatmaps.
"""
import argparse
import os
import re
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
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 20261210
AA = "ACDEFGHIKLMNPQRSTVWY"


def family(source):
    m = re.match(r"^(v4_pxd\d+)", source)
    if m:
        return m.group(1)
    return re.sub(r"_(rt|ms2|ccs)_[0-9a-f]{16}$", "", source)


try:
    import umap  # umap-learn
except ImportError:  # optional: t-SNE only
    umap = None


def accession_of(source):
    m = re.search(r"pxd(\d{6})(?!\d)", str(source), re.I)
    return f"PXD{m.group(1)}" if m else "NA"


def instrument_class(name):
    n = str(name).lower().strip()
    if n in ("na", "unknown", "", "nan", "instrument") or n.startswith("unknown|"):
        return "unknown"
    if "timstof" in n:
        return "timsTOF"
    if "astral" in n:
        return "Orbitrap Astral"
    if "sciex" in n or "tripletof" in n:
        return "SCIEX TOF"
    if any(k in n for k in ("orbitrap", "exactive", "exploris", "lumos", "ascend", "tribrid")):
        return "Orbitrap"
    if "ion_trap" in n or "ltq" in n:
        return "ion trap"
    return "other"


def load(out, label, holdout=(), vocab=None):
    rows = pd.read_csv(f"{out}/{label}_rows.tsv", sep="\t", keep_default_na=False)
    rows["family"] = rows["source"].map(family)
    if "accession" not in rows:
        rows["accession"] = rows["source"].map(accession_of)
    rows["dataset"] = np.where(rows["accession"].eq("NA"), rows["family"], rows["accession"])
    rows["split"] = np.where(rows["accession"].isin(holdout), "held out of training", "seen in training")
    rows["instrument_model"] = rows["instrument"]
    rows["activation"] = "NA"
    rows["iclass"] = rows["instrument"].map(instrument_class)
    if vocab is not None:
        # Structured checkpoints: `instrument` is the context key; expand it to its fields.
        v = vocab.set_index("key")
        hit = rows["instrument"].isin(v.index)
        if hit.any():
            keys = rows.loc[hit, "instrument"]
            for col in ("instrument_model", "activation"):
                rows.loc[hit, col] = keys.map(v[col]).replace("", "unknown").values
            model = keys.map(lambda k: " ".join(str(v.at[k, c]) for c in ("vendor", "series", "instrument_model")))
            rows.loc[hit, "iclass"] = model.map(instrument_class).values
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
    strat = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(x, y))
    grouped = list(GroupKFold(5).split(x, y, groups))
    # PCA and kNN are fitted on each training fold, so bound them by the smallest one.
    smallest_train = min(len(train) for train, _ in strat + grouped)
    # PCA(64) keeps the probe fast on 320-d embeddings; low-dim baselines pass through.
    k = min(64, x.shape[1], smallest_train)
    lr = make_pipeline(StandardScaler(), PCA(k, random_state=SEED), LogisticRegression(max_iter=1000, C=0.5))
    knn = make_pipeline(StandardScaler(), PCA(k, random_state=SEED),
                        KNeighborsClassifier(n_neighbors=min(15, smallest_train)))
    for name, model in (("linear", lr), ("knn15", knn)):
        for split, cv in (("random", strat), ("grouped", grouped)):
            try:
                out[f"{name}_{split}"] = cross_val_score(model, x, y, cv=cv, n_jobs=5).mean()
            except ValueError:  # every fold failed, e.g. a training fold with one class
                out[f"{name}_{split}"] = np.nan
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
    fig, axes = plt.subplots(3, 3, figsize=(21, 19))
    specs = [
        ("iclass", "instrument class", 8),
        ("instrument_model", "instrument model", 14),
        ("activation", "activation", 8),
        ("dataset", "dataset (top 14)", 14),
        ("split", "dataset held out of training?", 2),
        ("charge", "precursor charge", 8),
        ("tasks", "cohort task", 8),
    ]
    for ax, (col, name, top) in zip(axes.flat, specs):
        mapped, colors, cats = palette(rows[col].astype(str).tolist(), top)
        mapped = np.array(mapped)
        # Draw small classes last so they are not buried.
        for c in sorted(cats, key=lambda c: -(mapped == c).sum()):
            m = mapped == c
            ax.scatter(xy[m, 0], xy[m, 1], s=3, alpha=0.6, color=colors[c], label=f"{c} ({m.sum()})")
        ax.set_title(name)
        ax.legend(markerscale=4, fontsize=7, loc="best", framealpha=0.6)
    for ax, col, name in ((axes.flat[7], "length", "peptide length"), (axes.flat[8], "nce", "NCE (grey = none)")):
        v = pd.to_numeric(rows[col], errors="coerce").values
        has = ~np.isnan(v)
        ax.scatter(xy[~has, 0], xy[~has, 1], s=3, alpha=0.3, color="lightgray")
        if has.any():
            sc = ax.scatter(xy[has, 0], xy[has, 1], s=3, alpha=0.6, c=v[has], cmap="viridis")
            fig.colorbar(sc, ax=ax)
        ax.set_title(name)
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(title, fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=110)
    plt.close(fig)


def reduce(x):
    return PCA(min(50, x.shape[1], x.shape[0]), random_state=SEED).fit_transform(StandardScaler().fit_transform(x))


# Projections need more records than these neighbourhood sizes (t-SNE requires perplexity < n).
MIN_PROJECTION_RECORDS = 10


def tsne(x):
    perplexity = min(40.0, (x.shape[0] - 1) / 3)
    return TSNE(2, init="pca", perplexity=perplexity, random_state=SEED).fit_transform(reduce(x))


def umap2(x):
    n_neighbors = min(30, x.shape[0] - 1)
    return umap.UMAP(n_neighbors=n_neighbors, min_dist=0.2, random_state=SEED).fit_transform(reduce(x))


def dataset_clustering(x, rows, k=15):
    """Same-dataset neighbour enrichment: share of a record's k nearest neighbours (PCA-50
    space) from its own dataset, divided by that dataset's share of the cohort. 1 = no
    dataset structure. Returned per dataset with its split."""
    z = reduce(x)
    k = min(k, len(z) - 1)
    if k < 1:
        return pd.DataFrame(columns=["dataset", "split", "n", "same", "enrich"])
    # kneighbors() without X excludes each record by identity, also when vectors tie.
    _, idx = NearestNeighbors(n_neighbors=k).fit(z).kneighbors()
    ds = rows["dataset"].to_numpy(dtype=object)
    same = (ds[idx] == ds[:, None]).mean(1)
    share = rows["dataset"].map(rows["dataset"].value_counts(normalize=True)).values
    df = pd.DataFrame({"dataset": ds, "split": rows["split"].to_numpy(dtype=object), "enrich": same / share, "same": same})
    return df.groupby(["dataset", "split"], as_index=False).agg(n=("same", "size"), same=("same", "mean"), enrich=("enrich", "mean"))


def table_heatmaps(out, label, report_dir, used_ids):
    path = f"{out}/{label}_instrument_tables.tsv"
    t = pd.read_csv(path, sep="\t", keep_default_na=False)
    lines = []
    for table, g in t.groupby("table"):
        g = g[g["name"] != "(unused)"]
        if len(g) > 80:
            # Structured vocabularies have thousands of contexts: keep those the cohort uses.
            g = g[g["id"].isin(used_ids)]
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
    if not fn.empty:  # SWAP_N=0 or no observed MS2 in the swap subset
        fn = fn.merge(rows[["row", "instrument", "iclass", "split"]], on="row", how="left")
    ccs = s[(s["task"] == "ccs") & s["ccs_pred"].notna()].groupby("row")["ccs_pred"]
    rt = s[(s["task"] == "rt") & s["rt_pred"].notna()].groupby("row")["rt_pred"]
    res["ccs_swap_range_median"] = (ccs.max() - ccs.min()).median()
    res["ccs_swap_range_p95"] = (ccs.max() - ccs.min()).quantile(0.95)
    res["rt_swap_range_median"] = (rt.max() - rt.min()).median()
    res["rt_swap_range_p95"] = (rt.max() - rt.min()).quantile(0.95)
    return res, fn


def probe_lines(rows, mats, label):
    """Instrument-class separability on records with a known instrument class."""
    known = ~rows["iclass"].isin(["unknown", "other"])
    # Stratified 5-fold CV needs at least 5 records per class: drop rarer classes.
    counts = rows.loc[known, "iclass"].value_counts()
    known &= rows["iclass"].isin(counts[counts >= 5].index)
    y = rows.loc[known, "iclass"].values
    groups = rows.loc[known, "family"].values
    if len(set(y)) < 2 or len(set(groups)) < 5:
        return [f"Instrument-class probe skipped: {len(set(y))} classes, {len(set(groups))} families.", ""]
    maj = Counter(y).most_common(1)[0][1] / len(y)
    md = [
        f"Instrument-class probe on {known.sum()} records with a known instrument "
        f"({len(set(groups))} families; majority-class rate {maj:.3f}).",
        "",
        "| features | linear random | linear family-held-out | kNN random | kNN family-held-out | silhouette |",
        "|---|---|---|---|---|---|",
    ]
    p = probe(composition(rows)[known.values], y, groups)
    md.append(
        f"| baseline: length, charge, n_mods | {p['linear_random']:.3f} | {p['linear_grouped']:.3f} | {p['knn15_random']:.3f} | {p['knn15_grouped']:.3f} | - |"
    )
    for (mode, kind) in sorted(mats, key=lambda mk: (mk[1], mk[0])):
        x = mats[(mode, kind)][known.values]
        p = probe(x, y, groups)
        sil = silhouette_score(x, y, metric="cosine", sample_size=min(4000, len(y)), random_state=SEED)
        print(f"{label} probe {kind} {mode}", flush=True)
        md.append(
            f"| {kind} ({mode}) | {p['linear_random']:.3f} | {p['linear_grouped']:.3f} | {p['knn15_random']:.3f} | {p['knn15_grouped']:.3f} | {sil:.3f} |"
        )
    return md + [""]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("report_dir")
    ap.add_argument("labels", nargs="*")
    ap.add_argument("--holdout", default="", help="PXD accessions held out of training, joined with + or ,")
    ap.add_argument("--vocab", help="instrument_context_vocab.tsv of structured checkpoints")
    ap.add_argument("--kinds", default="peptide,ms2,ccs", help="embeddings to project")
    ap.add_argument("--cohort-note", default="scorecard 50879311 Validation cohort (family-stratified, <=120 per family and task)")
    args = ap.parse_args()
    out, report_dir = args.out, args.report_dir
    holdout = {a.strip().upper() for a in re.split(r"[+,]", args.holdout) if a.strip()}
    vocab = pd.read_csv(args.vocab, sep="\t", keep_default_na=False, dtype=str) if args.vocab else None
    kinds = [k for k in args.kinds.split(",") if k]
    labels = args.labels or sorted(
        {f[: -len("_rows.tsv")] for f in os.listdir(out) if f.endswith("_rows.tsv")}
    )
    os.makedirs(report_dir, exist_ok=True)
    md = ["# Embedding-space report", ""]
    md += [
        f"Cohort: {args.cohort_note}.",
        "`natural` = the record's own context (instrument/context key and NCE); `unknown` = instrument",
        "forced to id 0, NCE kept; `blind` = peptide + charge only (no instrument or NCE; theoretical precursor m/z).",
        "Grouped CV holds out whole dataset families.",
        f"Datasets held out of training: {', '.join(sorted(holdout)) or 'none'}.",
        f"Projections: t-SNE{' and UMAP' if umap is not None else ' (umap-learn not installed)'} on PCA-50 of standardized embeddings.",
        "",
    ]
    for label in labels:
        # Drop this label's assets from an earlier run: a rerun may skip some of them (few
        # records, SWAP_N=0) and the Trackio uploader would log the stale files as current.
        for f in os.listdir(report_dir):
            if re.fullmatch(rf"{re.escape(label)}_((tsne|umap|table)_.*\.png|swap_ms2\.tsv|dataset_clustering\.tsv)", f):
                os.remove(os.path.join(report_dir, f))
        rows, mats = load(out, label, holdout, vocab)
        n = len(rows)
        md += [f"## {label}", "", f"Records: {n}. Instrument classes: " + ", ".join(
            f"{k} {v}" for k, v in rows["iclass"].value_counts().items()
        ), "", "Held out vs seen: " + ", ".join(
            f"{k} {v}" for k, v in rows["split"].value_counts().items()
        ) + "; held-out datasets present: " + (", ".join(
            f"{a} {c}" for a, c in rows.loc[rows["split"].ne("seen in training"), "accession"].value_counts().items()
        ) or "none"), ""]
        mapped = rows["model_instrument_id"].eq(0) & ~rows["iclass"].eq("unknown")
        md.append(
            f"Records whose instrument is not in this checkpoint's vocabulary (fed as unknown): "
            f"{int(mapped.sum())} ({', '.join(sorted(set(rows.loc[mapped, 'instrument'])))[:400]})"
        )
        md.append("")

        md += probe_lines(rows, mats, label)

        # Movement when context is removed.
        modes = [m for m in ("unknown", "blind") if ("natural", "peptide") in mats and (m, "peptide") in mats]
        md += ["| embedding | " + " | ".join(f"median cos(natural, {m}) | p05" for m in modes) + " |",
               "|---|" + "---|---|" * len(modes)]
        has = rows["model_instrument_id"].values > 0
        for kind in ("peptide", "rt", "ccs", "ms2"):
            if ("natural", kind) in mats:
                cells = []
                for m in modes:
                    c = cos_rows(mats[("natural", kind)], mats[(m, kind)])[has]
                    # Every record may map to instrument id 0 (no known instrument).
                    cells.append(f"{np.median(c):.4f} | {np.quantile(c, 0.05):.4f}" if c.size else "n/a | n/a")
                md.append(f"| {kind} | " + " | ".join(cells) + " |")
        if n >= 2:
            rng = np.random.default_rng(SEED)
            a = rng.integers(0, n, 3000)
            b = (a + rng.integers(1, n, 3000)) % n  # never a itself
            ref = f"{np.median(cos_rows(mats[('natural', 'peptide')][a], mats[('natural', 'peptide')][b])):.4f}"
        else:
            ref = "n/a (fewer than two records)"
        md += ["", f"Reference: median cosine between random different records' peptide embeddings = {ref}.", ""]

        # Dataset clustering: seen vs held-out datasets.
        md += [
            "Same-dataset neighbour enrichment (15-NN in PCA-50; 1.0 = no dataset structure). "
            "Mean over datasets with >= 50 records; a large gap between seen and held-out datasets would "
            "mean the embedding encodes dataset identity learned in training.",
            "",
            "| features | seen datasets | held-out datasets | seen same-dataset share | held-out same-dataset share |",
            "|---|---|---|---|---|",
        ]
        cluster_rows = []
        feats = [("baseline: length, charge, n_mods", composition(rows))] + [
            (f"{kind} ({mode})", mats[(mode, kind)]) for kind in kinds for mode in ("natural", "blind") if (mode, kind) in mats
        ]
        for name, x in feats:
            d = dataset_clustering(x, rows)
            d = d[d["n"] >= 50]
            d.insert(0, "features", name)
            cluster_rows.append(d)
            g = d.groupby("split")
            e, sh = g["enrich"].mean(), g["same"].mean()
            md.append(
                f"| {name} | {e.get('seen in training', np.nan):.2f} | {e.get('held out of training', np.nan):.2f} | "
                f"{sh.get('seen in training', np.nan):.3f} | {sh.get('held out of training', np.nan):.3f} |"
            )
        pd.concat(cluster_rows).to_csv(f"{report_dir}/{label}_dataset_clustering.tsv", sep="\t", index=False, float_format="%.4f")
        md.append("")

        # Projections.
        methods = [("tsne", "t-SNE", tsne)] + ([("umap", "UMAP", umap2)] if umap is not None else [])
        if n < MIN_PROJECTION_RECORDS:
            md.append(f"Projections skipped: {n} records (need at least {MIN_PROJECTION_RECORDS}).")
            kinds_ = []
        else:
            kinds_ = kinds
        for kind in kinds_:
            for mode in ("natural", "blind"):
                if (mode, kind) not in mats:
                    continue
                for tag, title, fn_ in methods:
                    xy = fn_(mats[(mode, kind)])
                    png = f"{label}_{tag}_{kind}_{mode}.png"
                    scatter_panels(xy, rows, f"{label}: {kind} embedding, {mode} context, {title}", f"{report_dir}/{png}")
                    md.append(f"![{label} {kind} {mode} {title}]({png})")
                    print(f"{label} {tag} {kind} {mode}", flush=True)
        md.append("")

        # Swap.
        res, fn = swap_analysis(out, label, rows)
        md += [
            "Instrument swap (same record, every swapped context; structured checkpoints: unknown plus the cohort's contexts):",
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
                "| group | n | own instrument | unknown token | mean other instruments | best token | own is best | spread |",
                "|---|---|---|---|---|---|---|---|",
            ]
            kn = fn[fn["natural_id"] > 0]
            groups_ = list(kn.groupby("iclass")) + list(kn.groupby("split")) + [("all", kn)]
            for cls, g in groups_:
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
        md += table_heatmaps(out, label, report_dir, set(rows["model_instrument_id"]))
        md.append("")
        print(f"{label} done", flush=True)

    with open(f"{report_dir}/report.md", "w") as f:
        f.write("\n".join(md) + "\n")
    print("EMBED_ANALYZE=COMPLETE")


if __name__ == "__main__":
    main()
