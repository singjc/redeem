#!/usr/bin/env python3
"""Option B post hoc: does chain uncertainty help identification? (DESIGN.md "Rethink", B1/B2)

B1 (filter): drop pseudo-spectra whose spectrum_cv > c or agreement < a, targets and decoys
alike, recompute spectrum-level target-decoy q, and count peptides at 1% q (+ entrapment share).
B2 (rescore): 3-fold cross-validated linear discriminant (target vs decoy, Percolator's first
iteration) on Sage's score features, with and without spectrum_cv/agreement. Same folds, same
features otherwise, so the difference is the uncertainty columns.

Usage: b_uncertainty_eval.py runs/search_<tag>   (reads sage_model/results.sage.tsv and the
deconvolution's *.uncertainty.tsv in that directory)"""
import csv, glob, re, sys, zlib
import numpy as np

d = sys.argv[1]
unc_path = (glob.glob(f"{d}/*.uncertainty.tsv") or [None])[0]
assert unc_path, f"no *.uncertainty.tsv in {d}"
unc = {r["precursor_id"]: (float(r["spectrum_cv"]), float(r["agreement"]))
       for r in csv.DictReader(open(unc_path), delimiter="\t")}
psms = [r for r in csv.DictReader(open(f"{d}/sage_model/results.sage.tsv"), delimiter="\t") if r["rank"] == "1"]
missing = sum(r["scannr"] not in unc for r in psms)
print(f"# {len(psms)} rank-1 PSMs, {missing} without uncertainty row (kept, cv=0, agreement=1)")

pep = [re.sub(r"[^A-Z]", "", re.sub(r"\[.*?\]", "", r["peptide"])) for r in psms]
target = np.array([r["label"] == "1" for r in psms])
entrap = np.array(["_p_target" in r["proteins"] for r in psms])
cv = np.array([unc.get(r["scannr"], (0.0, 1.0))[0] for r in psms])
agree = np.array([unc.get(r["scannr"], (0.0, 1.0))[1] for r in psms])
base_score = np.array([float(r["sage_discriminant_score"]) for r in psms])


def q_values(score, is_target):
    o = np.argsort(-score, kind="stable")
    t = np.cumsum(is_target[o]); dcy = np.cumsum(~is_target[o])
    q = np.minimum.accumulate((dcy / np.maximum(t, 1))[::-1])[::-1]
    out = np.empty_like(q); out[o] = q
    return out


def count(score, keep):
    q = np.full(len(score), 1.0)
    q[keep] = q_values(score[keep], target[keep])
    ok = {}
    for i in np.where(keep & target & (q <= 0.01))[0]:
        ok[pep[i]] = entrap[i]
    e = sum(ok.values())
    return len(ok), e / max(len(ok), 1)


everything = np.ones(len(psms), bool)
n0, e0 = count(base_score, everything)
print("B1\tmax_cv\tmin_agreement\tspectra_kept\tpeptides_1pct\tentrapment_share")
print(f"B1\tinf\t0\t{len(psms)}\t{n0}\t{e0:.4f}")
for c in [np.inf, 2.0, 1.0, 0.5, 0.25]:
    for a in [0.0, 0.5, 0.75, 1.0]:
        if c == np.inf and a == 0.0:
            continue
        keep = (cv <= c) & (agree >= a)
        n, e = count(base_score, keep)
        print(f"B1\t{c}\t{a}\t{int(keep.sum())}\t{n}\t{e:.4f}")

feat_names = [k for k in ("sage_discriminant_score", "hyperscore", "delta_next", "delta_best", "matched_peaks",
                          "longest_b", "longest_y", "matched_intensity_pct", "fragment_ppm", "precursor_ppm",
                          "isotope_error", "poisson", "ln(precursor_ppm)") if k in psms[0]]
X0 = np.array([[float(r[k]) for k in feat_names] for r in psms])
Xu = np.column_stack([X0, cv, agree])
fold = np.array([zlib.crc32(r["scannr"].encode()) % 3 for r in psms])


def lda_rescore(X):
    s = np.empty(len(X))
    for f in range(3):
        tr, te = fold != f, fold == f
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        Z = (X[tr] - mu) / sd
        m1, m0 = Z[target[tr]].mean(0), Z[~target[tr]].mean(0)
        cov = np.cov(Z.T) + 1e-3 * np.eye(Z.shape[1])
        w = np.linalg.solve(cov, m1 - m0)
        s[te] = ((X[te] - mu) / sd) @ w
    return s

print("B2\tfeatures\tpeptides_1pct\tentrapment_share")
for name, X in [("sage", X0), ("sage+uncertainty", Xu)]:
    n, e = count(lda_rescore(X), everything)
    print(f"B2\t{name}\t{n}\t{e:.4f}")
