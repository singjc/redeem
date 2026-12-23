#!/usr/bin/env python3
"""Compare Sage results on dquartic pseudo-spectra (model vs raw window).

usage: compare_search.py runs/search_X   (expects {model,raw}.mgf and sage_{model,raw}/results.sage.tsv)

Per mode: spectra searched, target PSMs at 1% spectrum q, and how many of those match the
query peptide the pseudo-spectrum was built for (sequence without modifications), and how
many hit entrapment peptides (a false-discovery check).
"""
import re
import sys
from pathlib import Path

import csv
import statistics


def titles(mgf: Path) -> list[str]:
    return [l[6:].strip() for l in mgf.read_text().splitlines() if l.startswith("TITLE=")]


def bare(seq: str) -> str:
    return re.sub(r"[^A-Z]", "", re.sub(r"\(.*?\)|\[.*?\]", "", seq.split("/")[0]))


out = Path(sys.argv[1])
rows = []
for mode in ("model", "raw"):
    t = titles(out / f"{mode}.mgf")
    with open(out / f"sage_{mode}" / "results.sage.tsv") as fh:
        hits = [r for r in csv.DictReader(fh, delimiter="\t")
                if r["rank"] == "1" and r["label"] == "1" and float(r["spectrum_q"]) <= 0.01]
    # scannr is the MGF SCANS (1-based order) or the TITLE, depending on the Sage version.
    def query(s):
        s = str(s)
        m = re.search(r"(\d+)$", s)
        return t[int(m.group(1)) - 1] if s not in t and m and 0 < int(m.group(1)) <= len(t) else s
    same = sum(bare(r["peptide"]) == bare(query(r["scannr"])) for r in hits)
    # ProteoBench entrapment FASTA: entrapment peptides are tagged "_p_target".
    entrap = sum("_p_target" in r["proteins"] for r in hits)
    rows.append({"mode": mode, "spectra": len(t), "psms_1pct": len(hits), "match_query": same,
                 "entrapment": entrap,
                 "peptides_1pct": len({bare(r["peptide"]) for r in hits}), "median_peaks": 0})
    # peaks per spectrum
    n, k = [], 0
    for line in (out / f"{mode}.mgf").read_text().splitlines():
        if line == "BEGIN IONS":
            k = 0
        elif line and line[0].isdigit():
            k += 1
        elif line == "END IONS":
            n.append(k)
    rows[-1]["median_peaks"] = int(statistics.median(n)) if n else 0
print("\t".join(rows[0]))
for r in rows:
    print("\t".join(str(v) for v in r.values()))
