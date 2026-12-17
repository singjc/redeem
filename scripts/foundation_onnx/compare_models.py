#!/usr/bin/env python3
"""Score Andes, AlphaPeptDeep and Foundation (teacher + distilled) predictions on the F2 cohort.

Same records and formulas as foundation_f2_scorecard / scorecard_summary.py:
  RT  : harmonized minutes; MAE raw (models predicting the harmonized frame) and MAE after a
        per-source affine calibration (2-fold cross-fit by record parity, so no record calibrates
        itself), plus Pearson r after calibration. Calibration is applied to every model.
  CCS : MAE (A^2) and median relative error (%).
  MS2 : per-record cosine over the observed channel 0..3 fragments (b1+, b2+, y1+, y2+), no
        transform, exactly as the scorecard; mean over records.
Only records every model in a task can predict are compared (`common`), and the cross-check
against the scorecard's own teacher/student numbers is printed.

usage: compare_models.py targets.tsv meta.tsv andes_out/ apd_predictions.tsv [scores.tsv ...]
"""
import csv, json, math, re, sys
from collections import defaultdict
import numpy as np

HOLDOUT = {"PXD010012", "PXD010595", "PXD014525", "PXD049028", "PXD036782", "PXD044986"}


def acc(source):
    m = re.search(r"pxd(\d{6})(?!\d)", source or "", re.I)
    return f"PXD{m.group(1)}" if m else None


def rows(path):
    with open(path) as f:
        # Plain TSV (the scorecard writes fields verbatim): a leading quote is data, not quoting.
        return [r for r in csv.DictReader((l for l in f if not l.startswith("#")), delimiter="\t",
                                          quoting=csv.QUOTE_NONE)]


def fnum(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def main(targets_path, meta_path, andes_dir, apd_path, *score_paths):
    targets = rows(targets_path)
    meta = {r["corpus_record_index"]: r for r in rows(meta_path)}
    preds = {}  # model -> record -> (rt, ccs, ms2 rows [[b1,b2,y1,y2], ...])
    import glob, os
    for p in sorted(glob.glob(os.path.join(andes_dir, "pred_*.tsv"))):
        name = os.path.basename(p)[5:-4]
        d = {}
        for r in rows(p):
            v = [float(x) for x in r["ms2"].split(",")] if r["ms2"] else []
            ms2 = [v[i:i + 4] for i in range(0, len(v), 4)] if v else None
            d[r["corpus_record_index"]] = (fnum(r["rt"]), fnum(r["ccs"]), ms2)
        preds[name] = d
    apd = {}
    for r in rows(apd_path):
        if r["apd_supported"] == "1":
            apd[r["corpus_record_index"]] = (fnum(r["rt_pred"]), fnum(r["ccs_pred"]),
                                             json.loads(r["ms2"]) if r["ms2"] else None)
    preds["alphapeptdeep"] = apd
    # Which outputs each model provides.
    provides = {"andes_rt": {"rt"}, "andes_ms2": {"ms2"}, "alphapeptdeep": {"rt", "ccs", "ms2"}}
    # Foundation teacher and distilled students (incl. slim l2p64, l2p32s, int8 builds) predict
    # the harmonized RT frame; external models do not.
    foundation = re.compile(r"(teacher|l[12](p\d+s?)?)(_int8)?")
    harmonized = {m for m in preds if foundation.fullmatch(m)}
    for m in preds:
        provides.setdefault(m, {"rt", "ccs", "ms2"})

    by_task = defaultdict(list)
    for t in targets:
        by_task[t["task"]].append(t)
    order = ["teacher", "l2", "l1", "alphapeptdeep", "andes_rt", "andes_ms2"]
    models = [m for m in order if m in preds] + sorted(m for m in preds if m not in order)
    results = []

    def split_of(t):
        return "held-out" if acc(t["source"]) in HOLDOUT else "seen"

    # ---------- RT ----------
    rt_models = [m for m in models if "rt" in provides[m]]
    rt_recs = [t for t in by_task["rt"] if fnum(t["target"]) is not None
               and all(preds[m].get(t["corpus_record_index"], (None,))[0] is not None for m in rt_models)]
    y = np.array([float(t["target"]) for t in rt_recs])
    src = [t["source"] for t in rt_recs]
    idx = np.array([int(t["corpus_record_index"]) for t in rt_recs])
    split = np.array([split_of(t) for t in rt_recs])
    for m in rt_models:
        x = np.array([preds[m][t["corpus_record_index"]][0] for t in rt_recs])
        cal = np.full_like(x, np.nan)
        for s in set(src):
            ii = np.array([k for k, v in enumerate(src) if v == s])
            for fold in (0, 1):
                fit = ii[(idx[ii] % 2) != fold]
                app = ii[(idx[ii] % 2) == fold]
                if len(fit) == 0:
                    continue  # no opposite-parity record: calibration unavailable (NaN)
                if len(fit) < 3 or np.var(x[fit]) < 1e-12:
                    cal[app] = y[fit].mean()  # tiny source: constant from the other fold only
                    continue
                b = np.cov(x[fit], y[fit], ddof=0)[0, 1] / max(np.var(x[fit]), 1e-12)
                a = y[fit].mean() - b * x[fit].mean()
                cal[app] = a + b * x[app]
        for g, mask in [("all", np.ones(len(y), bool)), ("held-out", split == "held-out")]:
            cm = mask & np.isfinite(cal)
            row = {"task": "rt", "model": m, "group": g, "n": int(mask.sum()),
                   "n_cal": int(cm.sum()),
                   "mae_raw": float(np.mean(np.abs(x[mask] - y[mask]))) if m in harmonized else None,
                   "mae_cal": float(np.mean(np.abs(cal[cm] - y[cm]))) if cm.any() else None,
                   "pearson_cal": float(np.corrcoef(cal[cm], y[cm])[0, 1]) if cm.sum() > 1 else None}
            results.append(row)

    # ---------- CCS ----------
    ccs_models = [m for m in models if "ccs" in provides[m]]
    ccs_recs = [t for t in by_task["ccs"] if fnum(t["target"]) is not None
                and all(preds[m].get(t["corpus_record_index"], (None, None))[1] is not None for m in ccs_models)]
    for m in ccs_models:
        y = np.array([float(t["target"]) for t in ccs_recs])
        x = np.array([preds[m][t["corpus_record_index"]][1] for t in ccs_recs])
        rel = 100 * np.abs(x - y) / y
        results.append({"task": "ccs", "model": m, "group": "all", "n": len(y),
                        "mae": float(np.mean(np.abs(x - y))), "median_rel_pct": float(np.median(rel)),
                        "bias": float(np.mean(x - y))})

    # ---------- MS2 ----------
    ms2_models = [m for m in models if "ms2" in provides[m]]

    def cosine(frags, pred):
        dot = pp = tt = 0.0
        n = 0
        for k, ch, inten in frags:
            if k >= len(pred):
                return None
            p = pred[k][ch]
            dot += p * inten; pp += p * p; tt += inten * inten; n += 1
        d = math.sqrt(pp + 1e-8) * math.sqrt(tt + 1e-8)
        return max(-1.0, min(1.0, dot / d)) if n and d > 0 else None

    ms2_recs = []
    for t in by_task["ms2"]:
        frags = [(int(a), int(b), float(c)) for a, b, c in (f.split(":") for f in t["fragments"].split(";") if f)]
        cs = {}
        for m in ms2_models:
            p = preds[m].get(t["corpus_record_index"])
            c = cosine(frags, p[2]) if p and p[2] else None
            if c is None:
                break
            cs[m] = c
        else:
            ms2_recs.append((t, cs))
    for m in ms2_models:
        def fam(t):
            k = meta[t["corpus_record_index"]]["context_key"].lower()
            return "tof" if ("tof" in k or "tims" in k) else "orbitrap/other"
        for g in ("all", "held-out", "tof", "orbitrap/other"):
            v = [cs[m] for t, cs in ms2_recs
                 if g == "all" or (g == "held-out" and split_of(t) == "held-out") or fam(t) == g]
            results.append({"task": "ms2", "model": m, "group": g, "n": len(v),
                            "mean_cosine": float(np.mean(v)), "median_cosine": float(np.median(v))})

    print(f"common records: rt={len(rt_recs)}/{len(by_task['rt'])} ccs={len(ccs_recs)}/{len(by_task['ccs'])} "
          f"ms2={len(ms2_recs)}/{len(by_task['ms2'])}")
    cols = ["task", "model", "group", "n", "n_cal", "mae_raw", "mae_cal", "pearson_cal", "mae", "median_rel_pct",
            "bias", "mean_cosine", "median_cosine"]
    print("\t".join(cols))
    for r in results:
        print("\t".join("" if r.get(c) is None else (f"{r[c]:.4f}" if isinstance(r[c], float) else str(r[c])) for c in cols))

    # ---------- cross-check vs the scorecard's own numbers on the same records ----------
    for sp in score_paths:
        sc = defaultdict(dict)
        for r in rows(sp):
            if "@" in r["label"] or r["prediction"] in ("", "NA"):
                continue
            sc[(r["label"], r["task"])][r["corpus_record_index"]] = (float(r["target"]), float(r["prediction"]))
        for (label, task), d in sorted(sc.items()):
            # distill_post.sbatch labels students `student_<arm>` (l1, l2, l2p64, ...).
            mine = "teacher" if label in ("final92_avg48_50", "teacher") else (
                label[len("student_"):] if label.startswith("student_") else None)
            if mine not in preds:
                continue
            if task == "ms2":
                ids = [t["corpus_record_index"] for t, _ in ms2_recs]
                a = [d[i][1] for i in ids if i in d]
                b = [cs[mine] for t, cs in ms2_recs if t["corpus_record_index"] in d]
                if not a:
                    print(f"xcheck {label} ms2 n=0 (no shared records)")
                    continue
                print(f"xcheck {label} ms2 n={len(a)} scorecard={np.mean(a):.4f} andes_onnx={np.mean(b):.4f}")
            elif task in ("rt", "ccs"):
                k = 0 if task == "rt" else 1
                ids = [i for i in d if preds[mine].get(i) and preds[mine][i][k] is not None]
                diff = [abs(d[i][1] - preds[mine][i][k]) for i in ids]
                if not diff:
                    print(f"xcheck {label} {task} n=0 (no shared records)")
                    continue
                print(f"xcheck {label} {task} n={len(ids)} max|scorecard-onnx|={max(diff):.4g} "
                      f"mean={np.mean(diff):.4g}")


if __name__ == "__main__":
    main(*sys.argv[1:])
