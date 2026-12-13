#!/usr/bin/env python3
# usage: pseudo_stats.py deconv.parquet library.parquet
# Truth-free quality of pseudo-spectra: peaks kept, and cosine to the predicted library spectrum
# (pseudo-spectrum vs raw window), at 20 ppm.
import sys, numpy as np, pyarrow.parquet as pq
d = pq.read_table(sys.argv[1]).to_pydict()
lib = pq.read_table(sys.argv[2]).to_pydict()
L = {p: (np.array(m), np.array(i)) for p, m, i in zip(lib["precursor_id"], lib["mz"], lib["int"])}
def libcos(mz, I, lm, li):
    mz, I = np.asarray(mz), np.asarray(I)
    o = np.argsort(mz); mz, I = mz[o], I[o]
    obs = np.zeros(len(lm))
    for k, m in enumerate(lm):
        a, b = np.searchsorted(mz, m * (1 - 20e-6)), np.searchsorted(mz, m * (1 + 20e-6))
        obs[k] = I[a:b].sum()
    # Denominator over all observed peaks: unmatched intensity lowers the score.
    num = (obs * li).sum(); den = np.sqrt((I**2).sum()) * np.sqrt((li**2).sum())
    return num / den if den > 0 else 0.0
n = len(d["precursor_id"]); peaks, cp, cr, libfrac = [], [], [], []
for k in range(n):
    p = d["precursor_id"][k]
    if p not in L: continue
    lm, li = L[p]
    mz, I, s = np.array(d["ms2_mz"][k]), np.array(d["ms2_int"][k]), np.array(d["ms2_share"][k])
    if len(mz) == 0: continue
    raw = I / np.maximum(s, 1e-9)
    peaks.append(len(mz)); cp.append(libcos(mz, I, lm, li)); cr.append(libcos(mz, raw, lm, li))
q = lambda x: f"median {np.median(x):.3f} (p10 {np.percentile(x,10):.3f}, p90 {np.percentile(x,90):.3f})"
print(f"{len(peaks)} precursors | peaks kept {q(peaks)}")
print(f"library cosine: pseudo {q(cp)} | raw (kept peaks, unscaled) {q(cr)}")
