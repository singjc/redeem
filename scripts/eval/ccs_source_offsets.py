#!/usr/bin/env python3
"""CCS label agreement between CCS sources on shared unmodified (sequence, charge) identities.

Direct-CCS sources (converted v4 tables with a `ccs` column) are compared with CCS derived from
library 1/K0 (`PrecursorIonMobility`) by the corpus loader's Bruker Mason-Schamp conversion
(`ion_mobility_to_ccs_bruker`: N2, coefficient 1059.62245). Peptides with C or M are excluded
(fixed/variable modification conventions differ between sources), as are modified sequences.

Per source: median CCS per identity; then for every source pair the median and IQR of the
relative difference over shared identities, and each source's median offset from the
cross-source median of the identity (the leave-in consensus).

usage: ccs_source_offsets.py OUT.tsv NAME=PATH[:direct|:library] ...
"""
import gzip
import io
import subprocess
import sys

import numpy as np
import pandas as pd

GAS, COEF = 28.0, 1059.62245


def open_text(path):
    if path.endswith(".gz"):
        return io.TextIOWrapper(gzip.open(path), encoding="utf-8")
    if path.endswith(".zst"):
        proc = subprocess.Popen(["zstd", "-dc", path], stdout=subprocess.PIPE)
        return io.TextIOWrapper(proc.stdout, encoding="utf-8")
    return open(path, encoding="utf-8")


def load(path, kind):
    if kind == "direct":
        cols = ["modified_sequence", "precursor_charge", "ccs"]
        df = pd.read_csv(open_text(path), sep="\t", usecols=cols)[cols]
        df.columns = ["seq", "z", "ccs"]
        df["ccs"] = pd.to_numeric(df["ccs"], errors="coerce")
    else:
        cols = ["ModifiedPeptideSequence", "PrecursorCharge", "PrecursorMz", "PrecursorIonMobility"]
        # usecols keeps file order: reorder before renaming.
        df = pd.read_csv(open_text(path), sep="\t", usecols=cols)[cols].drop_duplicates(cols[:2])
        df.columns = ["seq", "z", "mz", "im"]
        for col in ("z", "mz", "im"):
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df.dropna()
        df = df[(df.im > 0) & (df.mz > 0) & (df.z > 0)]
        m = df.mz * df.z
        reduced = m * GAS / (m + GAS)
        df["ccs"] = df.im * df.z * COEF / np.sqrt(reduced)
        df = df[["seq", "z", "ccs"]]
    df = df.dropna()
    df["z"] = df["z"].astype(int)
    df = df[df.seq.str.fullmatch(r"[ADEFGHIKLNPQRSTVWY]+") & (df.ccs > 0)]
    return df.groupby(["seq", "z"]).ccs.median()


def main():
    out, specs = sys.argv[1], sys.argv[2:]
    series = {}
    for spec in specs:
        name, rest = spec.split("=", 1)
        path, kind = rest.rsplit(":", 1)
        try:
            series[name] = load(path, kind)
        except Exception as error:  # report and continue with the other sources
            print(f"{name}: skipped ({error})", flush=True)
            continue
        print(f"{name}: {len(series[name])} identities", flush=True)
    wide = pd.DataFrame(series)
    consensus = wide.median(axis=1)
    multi = wide.notna().sum(axis=1) >= 2
    rows = []
    for a in wide:
        d = 100 * (wide[a] - consensus) / consensus
        d = d[multi & wide[a].notna()]
        rows.append(dict(source=a, vs="consensus", n=len(d), median_pct=d.median(),
                         q25=d.quantile(0.25), q75=d.quantile(0.75)))
        for b in wide:
            if b <= a:
                continue
            shared = wide[[a, b]].dropna()
            if len(shared) < 50:
                continue
            r = 100 * (shared[a] - shared[b]) / shared[b]
            rows.append(dict(source=a, vs=b, n=len(r), median_pct=r.median(),
                             q25=r.quantile(0.25), q75=r.quantile(0.75)))
    t = pd.DataFrame(rows)
    t.to_csv(out, sep="\t", index=False, float_format="%.3f")
    print(t.to_string(index=False, float_format=lambda v: f"{v:.2f}"))


if __name__ == "__main__":
    main()
