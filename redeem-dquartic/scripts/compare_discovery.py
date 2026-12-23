"""Peptides at 1% spectrum q for a discovery benchmark: the direct Sage search of the run, Sage on
the dquartic pseudo-spectra (model and raw window), their union and the model's extra peptides,
each with entrapment hits (`_p_target`).
Usage: compare_discovery.py direct/results.sage.tsv runs/search_<tag>"""
import csv
import re
import sys


def peps(path):
    ok = {}
    for r in csv.DictReader(open(path), delimiter="\t"):
        if r["label"] == "1" and float(r["spectrum_q"]) <= 0.01:
            ok[re.sub(r"[^A-Z]", "", re.sub(r"\[.*?\]", "", r["peptide"]))] = "_p_target" in r["proteins"]
    return ok


d = peps(sys.argv[1])
m = peps(f"{sys.argv[2]}/sage_model/results.sage.tsv")
w = peps(f"{sys.argv[2]}/sage_raw/results.sage.tsv")
print("set\tpeptides_1pct\tentrapment\tshare")
for name, s in [("direct wide_window", d), ("pseudo (model)", m), ("pseudo (raw window)", w),
                ("direct + model", {**d, **m}), ("model only", {k: v for k, v in m.items() if k not in d})]:
    e = sum(s.values())
    print(f"{name}\t{len(s)}\t{e}\t{e / max(len(s), 1):.3f}")
