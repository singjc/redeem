"""Separation audit: do the pseudo-spectra keep the right fragments and drop the wrong ones, and
does that explain which peptides Sage identifies?

Usage (Codon, CPU job: the parquet lists need more memory than a login node allows):
  separation_audit.py out_prefix name=search_dir[:parquet] ...
e.g. raw=runs/search_X:raw.parquet sq=runs/search_X plain=runs/search_joint_60235673_steps_1

Reference: the union over all runs of rank-1 target PSMs at 1% spectrum q, mapped by precursor
id (scannr) to one peptide (lowest q wins on conflicts). Each run's pseudo-spectrum of that
precursor is then matched against the peptide's b/y ions (1+, and 2+ for precursor charge >= 3),
20 ppm, m/z 150-2000, as Sage is configured. Per (precursor, run):
  peaks      pseudo-spectrum peaks
  ions_raw   theoretical ions present in the raw window spectrum of the same precursor
  recall     fraction of ions_raw still present (intensity > 0) in the pseudo-spectrum
  explained  fraction of pseudo-spectrum intensity on the peptide's ions (precision proxy)
  found      Sage identified this peptide from this precursor at 1% q in this run
Writes <out_prefix>.tsv (one row per precursor and run) and prints a summary: medians per run,
and the Sage ID rate in recall x explained bins pooled over runs (does separation predict IDs?).
"""
import csv, re, sys, collections
import numpy as np
import pyarrow.parquet as pq
import pyarrow.compute as pc
import pyarrow as pa

PROTON, H2O = 1.007276, 18.010565
AA = dict(G=57.02146, A=71.03711, S=87.03203, P=97.05276, V=99.06841, T=101.04768, C=103.00919,
          L=113.08406, I=113.08406, N=114.04293, D=115.02694, Q=128.05858, K=128.09496,
          E=129.04259, M=131.04049, H=137.05891, F=147.06841, R=156.10111, Y=163.06333,
          W=186.07931, U=150.95364, O=237.14773)


def residues(pep):
    """Residue masses with Sage's inline [+x] mods folded into the preceding residue."""
    out = []
    for aa, mod in re.findall(r"([A-Z])((?:\[[-+0-9.]+\])*)", pep):
        out.append(AA[aa] + sum(float(x) for x in re.findall(r"\[([-+0-9.]+)\]", mod)))
    return np.array(out)


def ions(pep, charge):
    r = residues(pep)
    pre = np.cumsum(r)[:-1]
    b = pre + PROTON
    y = r.sum() - pre + H2O + PROTON
    mz = [b, y]
    if charge >= 3:
        mz += [(b + PROTON) / 2, (y + PROTON) / 2]
    mz = np.concatenate(mz)
    return np.sort(mz[(mz >= 150) & (mz <= 2000)])


def matched(mz, inten, theo, ppm=20e-6):
    """Per theoretical ion: summed intensity of peaks within ppm."""
    if len(mz) == 0:
        return np.zeros(len(theo))
    o = np.argsort(mz)
    mz, inten = mz[o], inten[o]
    cs = np.concatenate([[0.0], np.cumsum(inten)])
    lo = np.searchsorted(mz, theo * (1 - ppm))
    hi = np.searchsorted(mz, theo * (1 + ppm), side="right")
    return cs[hi] - cs[lo]


def psms(path):
    """precursor id -> (stripped-free peptide string, q) for rank-1 targets at 1% q."""
    out = {}
    for r in csv.DictReader(open(path), delimiter="\t"):
        if r["label"] == "1" and r["rank"] == "1" and float(r["spectrum_q"]) <= 0.01:
            out[r["scannr"]] = (r["peptide"], float(r["spectrum_q"]), int(r["charge"]))
    return out


def strip(p):
    return re.sub(r"[^A-Z]", "", re.sub(r"\[.*?\]", "", p))


def load(path, ids):
    t = pq.read_table(path, columns=["precursor_id", "ms2_mz", "ms2_int"])
    t = t.filter(pc.is_in(t.column("precursor_id"), value_set=pa.array(sorted(ids))))
    return {p: (np.asarray(m, dtype=np.float64), np.asarray(i, dtype=np.float64))
            for p, m, i in zip(t.column("precursor_id").to_pylist(), t.column("ms2_mz").to_pylist(),
                               t.column("ms2_int").to_pylist())}


def main():
    out_prefix, specs = sys.argv[1], sys.argv[2:]
    runs = []
    for s in specs:
        name, rest = s.split("=", 1)
        d, _, pqname = rest.partition(":")
        sage = "sage_raw" if pqname == "raw.parquet" else "sage_model"
        runs.append((name, f"{d}/{pqname or 'model.parquet'}", psms(f"{d}/{sage}/results.sage.tsv")))
        print(f"{name}: {len(runs[-1][2])} PSMs at 1% q", flush=True)
    ref = {}
    for _, _, p in runs:
        for pid, v in p.items():
            if pid not in ref or v[1] < ref[pid][1]:
                ref[pid] = v
    print(f"reference precursors: {len(ref)}", flush=True)
    raw_name = runs[0][0]
    spectra = {}
    for name, path, _ in runs:
        spectra[name] = load(path, ref.keys())
        print(f"loaded {name}: {len(spectra[name])}", flush=True)
    theo = {pid: ions(v[0], v[2]) for pid, v in ref.items()}
    rows = []
    for name, _, found in runs:
        for pid, (pep, _, _) in ref.items():
            th = theo[pid]
            rm, ri = spectra[raw_name].get(pid, (np.zeros(0), np.zeros(0)))
            in_raw = matched(rm, ri, th) > 0
            m, i = spectra[name].get(pid, (np.zeros(0), np.zeros(0)))
            mi = matched(m, i, th)
            tot = i.sum()
            n_raw = int(in_raw.sum())
            rows.append(dict(run=name, precursor=pid, peptide=strip(pep), peaks=len(m), ions_raw=n_raw,
                             recall=float(((mi > 0) & in_raw).sum() / n_raw) if n_raw else float("nan"),
                             explained=float(mi.sum() / tot) if tot > 0 else 0.0,
                             found=int(pid in found and strip(found[pid][0]) == strip(pep))))
    with open(f"{out_prefix}.tsv", "w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    by = collections.defaultdict(list)
    for r in rows:
        by[r["run"]].append(r)
    print("\nrun\tfound\tempty\tpeaks_med\trecall_med\texplained_med\trecall_med(found)\texplained_med(found)\trecall_med(lost)\texplained_med(lost)")
    for name, _, _ in runs:
        rs = by[name]
        f = [r for r in rs if r["found"]]
        lo = [r for r in rs if not r["found"]]
        med = lambda xs, k: np.nanmedian([x[k] for x in xs]) if xs else float("nan")
        print(f"{name}\t{len(f)}\t{np.mean([r['peaks'] == 0 for r in rs]):.3f}\t{med(rs, 'peaks'):.0f}\t"
              f"{med(rs, 'recall'):.3f}\t{med(rs, 'explained'):.3f}\t{med(f, 'recall'):.3f}\t"
              f"{med(f, 'explained'):.3f}\t{med(lo, 'recall'):.3f}\t{med(lo, 'explained'):.3f}")
    rb = [0, 0.25, 0.5, 0.75, 1.01]
    eb = [0, 0.05, 0.1, 0.2, 0.4, 1.01]
    for title, sel in [("pooled", rows)] + [(n, by[n]) for n, _, _ in runs]:
        print(f"\nSage ID rate by recall (rows) x explained (cols), {title}; cells: rate (n)")
        print("recall\\expl\t" + "\t".join(f"{eb[j]:.2f}-{eb[j+1]:.2f}" for j in range(len(eb) - 1)))
        for a in range(len(rb) - 1):
            cells = []
            for j in range(len(eb) - 1):
                c = [r["found"] for r in sel if r["peaks"] > 0 and rb[a] <= r["recall"] < rb[a + 1]
                     and eb[j] <= r["explained"] < eb[j + 1]]
                cells.append(f"{np.mean(c):.2f} ({len(c)})" if c else "-")
            print(f"{rb[a]:.2f}-{rb[a+1]:.2f}\t" + "\t".join(cells))


if __name__ == "__main__":
    main()
