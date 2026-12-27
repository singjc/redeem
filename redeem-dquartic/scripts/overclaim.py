"""Do co-eluting single-query pseudo-spectra claim the same fragment intensity, and does it matter?

Usage (Codon CPU job): overclaim.py store.parquet search_dir out_dir [entrapment_tag]
  store.parquet  the run's dquartic store (window, lo, hi per spectrum)
  search_dir     a single-query deconvolve search dir (model.parquet + sage_model/results.sage.tsv)
  out_dir        writes overclaim.tsv (one row per candidate) and projected.mgf

The single-query model scores each candidate independently (sigmoid shares), so nothing stops two
co-eluting candidates in the same isolation window from each claiming most of one fragment. Per
candidate a and each of its peaks, the summed claim is
    claim = share_a + sum_b overlap(a, b) * share_b(same track, 10 ppm)
over candidates b in the same window, with overlap the fraction of a's extraction cycles that b
shares (the stored shares are integrated over each candidate's own 32 cycles, so this is an
approximation). claim > 1 means the candidates together claim more than the observed intensity.

projected.mgf: the same pseudo-spectra after a post-hoc mixture-consistency projection: each
peak's intensity divided by max(1, claim), peaks whose projected share falls below 0.05 dropped.
That is the inference-only version of "make the candidates agree", searchable with Sage.
"""
import csv, re, sys, collections
import numpy as np
import pyarrow.parquet as pq
import pyarrow.compute as pc

PPM = 10e-6
MIN_SHARE = 0.05


def main():
    store, sdir, out = sys.argv[1], sys.argv[2], sys.argv[3]
    tag = sys.argv[4] if len(sys.argv) > 4 else "_p_target"
    win = pq.read_table(store, columns=["window", "lo", "hi"]).to_pandas().drop_duplicates("window")
    win = win.sort_values("lo").reset_index(drop=True)
    lo, hi, wid = win["lo"].to_numpy(), win["hi"].to_numpy(), win["window"].to_numpy()
    t = pq.read_table(f"{sdir}/model.parquet", columns=["precursor_id", "mz", "charge", "rt", "ms2_mz", "ms2_int", "ms2_share"])
    ids = t.column("precursor_id").to_pylist()
    mz = t.column("mz").to_numpy()
    charge = t.column("charge").to_numpy()
    rt = t.column("rt")
    rt0 = pc.list_element(rt, 0).to_numpy()
    rts = rt.to_pylist()
    rt1 = np.array([r[-1] for r in rts])
    del rts
    pmz = [np.asarray(x, dtype=np.float64) for x in t.column("ms2_mz").to_pylist()]
    pint = [np.asarray(x, dtype=np.float64) for x in t.column("ms2_int").to_pylist()]
    psh = [np.asarray(x, dtype=np.float64) for x in t.column("ms2_share").to_pylist()]
    del t
    n = len(ids)
    print(f"{n} candidates, {len(win)} windows", flush=True)
    # Window: the one whose centre is nearest among those containing the precursor m/z.
    w_of = np.full(n, -1)
    for i in range(n):
        inside = np.nonzero((lo <= mz[i]) & (mz[i] < hi))[0]
        if len(inside):
            w_of[i] = wid[inside[np.argmin(np.abs((lo[inside] + hi[inside]) / 2 - mz[i]))]]
    # Sort peaks once.
    for i in range(n):
        o = np.argsort(pmz[i])
        pmz[i], pint[i], psh[i] = pmz[i][o], pint[i][o], psh[i][o]
    claim = [None] * n
    nbrs = np.zeros(n, dtype=int)
    by_w = collections.defaultdict(list)
    for i in range(n):
        by_w[w_of[i]].append(i)
    for w, members in by_w.items():
        members = np.array(sorted(members, key=lambda i: rt0[i]))
        s0, s1 = rt0[members], rt1[members]
        for j, a in enumerate(members):
            if len(pmz[a]) == 0:
                claim[a] = np.zeros(0)
                continue
            span = max(rt1[a] - rt0[a], 1e-6)
            # Candidates whose extraction range overlaps a's: start before a's end, end after a's start.
            cand = members[(s0 < rt1[a]) & (s1 > rt0[a])]
            cand = cand[cand != a]
            if w == -1:
                cand = cand[:0]
            mzs, ws = [], []
            for b in cand:
                f = (min(rt1[a], rt1[b]) - max(rt0[a], rt0[b])) / span
                if f > 0 and len(pmz[b]):
                    mzs.append(pmz[b])
                    ws.append(psh[b] * f)
            nbrs[a] = len(mzs)
            c = psh[a].copy()
            if mzs:
                m = np.concatenate(mzs)
                v = np.concatenate(ws)
                o = np.argsort(m)
                m, v = m[o], v[o]
                cs = np.concatenate([[0.0], np.cumsum(v)])
                l = np.searchsorted(m, pmz[a] * (1 - PPM))
                h = np.searchsorted(m, pmz[a] * (1 + PPM), side="right")
                c += cs[h] - cs[l]
            claim[a] = c
    # Sage outcomes for the single-query search.
    found, entrap = {}, {}
    for r in csv.DictReader(open(f"{sdir}/sage_model/results.sage.tsv"), delimiter="\t"):
        if r["label"] == "1" and r["rank"] == "1" and float(r["spectrum_q"]) <= 0.01:
            found[r["scannr"]] = re.sub(r"[^A-Z]", "", re.sub(r"\[.*?\]", "", r["peptide"]))
            entrap[r["scannr"]] = tag in r["proteins"]
    rows = []
    with open(f"{out}/projected.mgf", "w") as mgf:
        for i in range(n):
            tot = pint[i].sum()
            c = claim[i]
            over = float((pint[i] * (c > 1.2)).sum() / tot) if tot > 0 else 0.0
            excess = float((pint[i] * np.clip(1 - 1 / np.maximum(c, 1), 0, 1)).sum() / tot) if tot > 0 else 0.0
            rows.append((ids[i], int(w_of[i]), int(nbrs[i]), len(pint[i]), over, excess,
                         int(ids[i] in found), int(entrap.get(ids[i], False)), found.get(ids[i], "")))
            if len(c):
                keep = psh[i] / np.maximum(c, 1) >= MIN_SHARE
                peaks = zip(pmz[i][keep], (pint[i] / np.maximum(c, 1))[keep])
                mgf.write(f"BEGIN IONS\nTITLE={ids[i]}\nSCANS={i + 1}\nRTINSECONDS={rt0[i] + (rt1[i] - rt0[i]) / 2:.3f}\n"
                          f"PEPMASS={mz[i]:.6f}\nCHARGE={charge[i]}+\n")
                mgf.writelines(f"{m:.5f} {v:.2f}\n" for m, v in peaks)
                mgf.write("END IONS\n")
    with open(f"{out}/overclaim.tsv", "w") as f:
        f.write("precursor\twindow\tneighbours\tpeaks\toverclaimed\texcess\tfound\tentrapment\tpeptide\n")
        for r in rows:
            f.write("\t".join(map(str, r)) + "\n")
    # Summary.
    a = np.array([(r[2], r[3], r[4], r[5], r[6], r[7]) for r in rows], dtype=float)
    ne = a[:, 1] > 0
    print(f"non-empty {ne.sum()}  neighbours median {np.median(a[ne, 0]):.0f}")
    print(f"intensity on peaks with claim > 1.2: median {np.median(a[ne, 2]):.3f}, mean {a[ne, 2].mean():.3f}")
    print(f"excess fraction (intensity the projection would remove): median {np.median(a[ne, 3]):.3f}, mean {a[ne, 3].mean():.3f}")
    bins = [0, 0.1, 0.25, 0.5, 0.75, 1.01]
    print("overclaimed bin\tn\tID rate\tentrapment share of IDs")
    for k in range(len(bins) - 1):
        s = ne & (a[:, 2] >= bins[k]) & (a[:, 2] < bins[k + 1])
        ids_ = s & (a[:, 4] == 1)
        print(f"{bins[k]:.2f}-{bins[k + 1]:.2f}\t{s.sum()}\t{a[s, 4].mean() if s.any() else 0:.3f}\t"
              f"{a[ids_, 5].mean() if ids_.any() else 0:.4f}")
    # Same peptide identified from several candidates in one window (shared fragments).
    dup = collections.Counter((r[1], r[8]) for r in rows if r[6])
    print(f"IDs whose peptide is also identified from another candidate of the same window: "
          f"{sum(v for v in dup.values() if v > 1)} of {sum(dup.values())}")


if __name__ == "__main__":
    main()
