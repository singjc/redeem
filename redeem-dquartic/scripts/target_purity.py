"""How pure is each candidate's *training target*, under three definitions of "own"?

Usage (Codon CPU job): target_purity.py store.parquet queries.tsv n_sample out.tsv

The joint model's target is the whole narrow source window: every track of the candidate's
narrow window counts as "own". The single-query 40k model was instead trained with
`--peptide-target 0.8` (src/library.rs): only own-window tracks co-eluting with the peptide's
library-matched fragments count. This script measures, per identified query (peptidoform/charge
from the store's queries.tsv), on the narrow store itself:

  window   purity of the whole narrow window block (b/y-matched intensity / total), i.e. the
           purity of the joint model's target;
  ms1      library-free narrowing: tracks whose XIC has cosine >= C to the precursor's MS1
           isotope XIC; purity of the kept set and b/y recall (matched intensity kept);
  pep      `peptide_target`-style narrowing (upper bound, needs the peptide): reference XIC =
           summed XIC of b/y-matched tracks, keep tracks with cosine >= C.

Tracks: peaks of the block's 32 cycles centred at the query RT, clustered at 20 ppm. b/y ions
(1+, and 2+ for z >= 3) matched at 20 ppm. Intensities are the store's u16 grid decoded with
I = 2^(q/1024) - 1. Writes one row per query and prints medians for C in {0.6, 0.8}.
"""
import re
import sys
import numpy as np
import pyarrow.parquet as pq

PROTON, H2O, ISO = 1.007276, 18.010565, 1.0033548
PPM, MS1_PPM, T = 20e-6, 10e-6, 32
AA = dict(G=57.02146, A=71.03711, S=87.03203, P=97.05276, V=99.06841, T=101.04768, C=103.00919,
          L=113.08406, I=113.08406, N=114.04293, D=115.02694, Q=128.05858, K=128.09496,
          E=129.04259, M=131.04049, H=137.05891, F=147.06841, R=156.10111, Y=163.06333,
          W=186.07931, U=150.95364, O=237.14773)
UNIMOD = {1: 42.010565, 4: 57.021464, 5: 43.005814, 7: 0.984016, 21: 79.966331, 35: 15.994915,
          34: 14.01565, 36: 28.0313, 37: 42.04695, 121: 114.042927, 122: 27.994915}


def ions(pep_id):
    """b/y m/z for `SEQ(UniMod:n).../z`; None when a mod is unknown."""
    seq, z = pep_id.rsplit("/", 1)
    parts = re.findall(r"([A-Z])((?:\(UniMod:\d+\))*)|(\([^)]*\))", seq)
    res = []
    for aa, mods, stray in parts:
        if stray:  # leading mod (e.g. N-term acetyl) folds into the next residue
            m = re.match(r"\(UniMod:(\d+)\)", stray)
            if not m or int(m.group(1)) not in UNIMOD:
                return None, 0
            res.append(("+", UNIMOD[int(m.group(1))]))
            continue
        d = 0.0
        for u in re.findall(r"\(UniMod:(\d+)\)", mods):
            if int(u) not in UNIMOD:
                return None, 0
            d += UNIMOD[int(u)]
        res.append((aa, AA[aa] + d))
    masses, carry = [], 0.0
    for aa, m in res:
        if aa == "+":
            carry += m
        else:
            masses.append(m + carry)
            carry = 0.0
    if not masses:
        return None, 0
    r = np.array(masses)
    z = int(z)
    pre = np.cumsum(r)[:-1]
    b, y = pre + PROTON, r.sum() - pre + H2O + PROTON
    mz = [b, y] + ([(b + PROTON) / 2, (y + PROTON) / 2] if z >= 3 else [])
    mz = np.concatenate(mz)
    return np.sort(mz[(mz >= 150) & (mz <= 2000)]), z


def cluster_tracks(mz, inten, cyc, n_cycles):
    """20 ppm m/z clusters -> (track m/z centroid, XIC [n_cycles])."""
    o = np.argsort(mz)
    mz, inten, cyc = mz[o], inten[o], cyc[o]
    brk = np.nonzero(np.diff(mz) > mz[:-1] * 2 * PPM)[0] + 1
    out_mz, out_x = [], []
    for seg in np.split(np.arange(len(mz)), brk):
        xic = np.zeros(n_cycles)
        np.add.at(xic, cyc[seg], inten[seg])
        out_mz.append(float(np.average(mz[seg], weights=inten[seg] + 1e-9)))
        out_x.append(xic)
    return np.array(out_mz), np.array(out_x)


def cos_rows(x, ref):
    num = x @ ref
    den = np.linalg.norm(x, axis=1) * np.linalg.norm(ref) + 1e-12
    return num / den


def main():
    store, queries, n_sample, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
    t = pq.read_table(store, columns=["level", "window", "lo", "hi", "rt", "mz", "int"]).to_pydict()
    lv = np.array(t["level"])
    wn, lo, hi, rt = (np.array(t[k]) for k in ("window", "lo", "hi", "rt"))
    ms2 = np.nonzero(lv == 2)[0]
    ms1 = np.nonzero(lv == 1)[0]
    ms1 = ms1[np.argsort(rt[ms1])]
    ms1_rt = rt[ms1]
    # Per window id: scan row indices sorted by rt, and the window's lo/hi.
    by_w = {}
    for i in ms2:
        by_w.setdefault(wn[i], []).append(i)
    wlo, whi = {}, {}
    for w, rows_ in by_w.items():
        rows_ = np.array(rows_)
        by_w[w] = rows_[np.argsort(rt[rows_])]
        wlo[w], whi[w] = lo[rows_[0]], hi[rows_[0]]
    dec = lambda q: np.exp2(np.asarray(q, dtype=np.float64) / 1024.0) - 1.0
    qs = [l.split("\t") for l in open(queries).read().splitlines()[1:]]
    rng = np.random.default_rng(0)
    qs = [qs[i] for i in rng.permutation(len(qs))[:n_sample]]
    hdr = ["precursor", "n_tracks", "ions_matched", "pur_window"]
    for c in ("06", "08"):
        hdr += [f"ms1_keep_{c}", f"ms1_pur_{c}", f"ms1_rec_{c}", f"pep_keep_{c}", f"pep_pur_{c}", f"pep_rec_{c}"]
    rows_out = []
    for pid, qmz, qz, qrt in qs:
        qmz, qz, qrt = float(qmz), int(qz), float(qrt)
        theo, _ = ions(pid)
        if theo is None:
            continue
        win = [w for w in by_w if wlo[w] <= qmz < whi[w]]
        if not win:
            continue
        w = min(win, key=lambda w: abs((wlo[w] + whi[w]) / 2 - qmz))
        scans = by_w[w]
        c0 = int(np.searchsorted(rt[scans], qrt))
        a = max(0, min(c0 - T // 2, len(scans) - T))
        scans = scans[a:a + T]
        n_cyc = len(scans)
        mzs, ins, cycs = [], [], []
        for ci, i in enumerate(scans):
            m = np.asarray(t["mz"][i], dtype=np.float64)
            mzs.append(m)
            ins.append(dec(t["int"][i]))
            cycs.append(np.full(len(m), ci))
        if not mzs or sum(map(len, mzs)) == 0:
            continue
        tmz, xic = cluster_tracks(np.concatenate(mzs), np.concatenate(ins), np.concatenate(cycs), n_cyc)
        tot = xic.sum(1)
        # b/y matching at 20 ppm.
        j = np.searchsorted(theo, tmz)
        best = np.minimum(np.abs(theo[np.clip(j, 0, len(theo) - 1)] - tmz),
                          np.abs(theo[np.clip(j - 1, 0, len(theo) - 1)] - tmz))
        is_by = best <= tmz * PPM
        # MS1 isotope XIC on the same cycle grid (nearest MS1 scan per cycle).
        near = np.clip(np.searchsorted(ms1_rt, rt[scans]), 0, len(ms1) - 1)
        m1 = np.zeros(n_cyc)
        for ci, i in enumerate(ms1[near]):
            m = np.asarray(t["mz"][i], dtype=np.float64)
            v = dec(t["int"][i])
            for k in range(4):
                iso = qmz + k * ISO / qz
                l_, h_ = np.searchsorted(m, iso * (1 - MS1_PPM)), np.searchsorted(m, iso * (1 + MS1_PPM))
                m1[ci] += v[l_:h_].sum()
        ref_pep = xic[is_by].sum(0) if is_by.any() else None
        total = tot.sum()
        row = [pid, len(tmz), int(is_by.sum()), float(tot[is_by].sum() / total)]
        for c in (0.6, 0.8):
            for ref in (m1, ref_pep):
                if ref is None or ref.sum() == 0:
                    row += [np.nan, np.nan, np.nan]
                    continue
                keep = cos_rows(xic, ref) >= c
                kept = tot[keep].sum()
                row += [float(kept / total),
                        float(tot[keep & is_by].sum() / max(kept, 1e-9)),
                        float(tot[keep & is_by].sum() / max(tot[is_by].sum(), 1e-9))]
        rows_out.append(row)
        if len(rows_out) % 250 == 0:
            print(f"{len(rows_out)} done", flush=True)
    with open(out, "w") as f:
        f.write("\t".join(hdr) + "\n")
        for r in rows_out:
            f.write("\t".join(str(x) for x in r) + "\n")
    a = np.array([r[1:] for r in rows_out], dtype=float)
    med = lambda k: np.nanmedian(a[:, k])
    print(f"\n{len(rows_out)} queries | tracks med {med(0):.0f} | b/y matched med {med(1):.0f}")
    print(f"whole-window target purity: median {med(2):.4f} (p25 {np.nanpercentile(a[:, 2], 25):.4f}, p75 {np.nanpercentile(a[:, 2], 75):.4f})")
    print("narrowing\tkeep\tpurity\tb/y recall")
    names = ["ms1 cos>=0.6", "pep cos>=0.6", "ms1 cos>=0.8", "pep cos>=0.8"]
    for b, name in enumerate(names):
        k = 3 + b * 3
        print(f"{name}\t{med(k):.3f}\t{med(k + 1):.4f}\t{med(k + 2):.3f}")


if __name__ == "__main__":
    main()
