#!/usr/bin/env python3
"""Compare Sage results on dquartic pseudo-spectra (model vs raw window).

usage: compare_search.py runs/search_X   (expects {model,raw}.mgf and sage_{model,raw}/results.sage.tsv)

Per mode: spectra searched, target PSMs at 1% spectrum q, and how many of those match the
query peptide the pseudo-spectrum was built for (sequence without modifications).
"""
import re
import sys
from pathlib import Path

import pandas as pd


def titles(mgf: Path) -> list[str]:
    return [l[6:].strip() for l in mgf.read_text().splitlines() if l.startswith("TITLE=")]


def bare(seq: str) -> str:
    return re.sub(r"[^A-Z]", "", re.sub(r"\(.*?\)|\[.*?\]", "", seq.split("/")[0]))


out = Path(sys.argv[1])
rows = []
for mode in ("model", "raw"):
    t = titles(out / f"{mode}.mgf")
    df = pd.read_csv(out / f"sage_{mode}" / "results.sage.tsv", sep="\t")
    df = df[(df["rank"] == 1)]
    hits = df[(df["label"] == 1) & (df["spectrum_q"] <= 0.01)].copy()
    # scannr is the MGF SCANS (1-based order) or the TITLE, depending on the Sage version.
    def query(s):
        s = str(s)
        m = re.search(r"(\d+)$", s)
        return t[int(m.group(1)) - 1] if s not in t and m and 0 < int(m.group(1)) <= len(t) else s
    hits["query"] = hits["scannr"].map(query)
    same = (hits["peptide"].map(bare) == hits["query"].map(bare)).sum()
    rows.append({"mode": mode, "spectra": len(t), "psms_1pct": len(hits), "match_query": int(same),
                 "peptides_1pct": hits["peptide"].map(bare).nunique(),
                 "median_peaks": None})
    # peaks per spectrum
    n, k = [], 0
    for line in (out / f"{mode}.mgf").read_text().splitlines():
        if line == "BEGIN IONS":
            k = 0
        elif line and line[0].isdigit():
            k += 1
        elif line == "END IONS":
            n.append(k)
    rows[-1]["median_peaks"] = int(pd.Series(n).median()) if n else 0
print(pd.DataFrame(rows).to_string(index=False))
