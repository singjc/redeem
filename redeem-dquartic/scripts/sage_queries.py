"""Sage results -> dquartic queries: targets at 1% spectrum q (entrapment `_p_target` excluded),
best PSM per modified precursor; RT in seconds, UniMod-style modifications.
Usage: sage_queries.py results.sage.tsv queries.tsv [max_q [all]]
max_q (default 0.01) loosens the cut for discovery candidates; `all` keeps entrapment peptides so
a re-search can estimate its false discoveries."""
import csv
import re
import sys

max_q = float(sys.argv[3]) if len(sys.argv) > 3 else 0.01
keep_entrapment = len(sys.argv) > 4 and sys.argv[4] == "all"
best = {}
for r in csv.DictReader(open(sys.argv[1]), delimiter="\t"):
    if r["label"] != "1" or float(r["spectrum_q"]) > max_q or ("_p_target" in r["proteins"] and not keep_entrapment):
        continue
    seq = re.sub(r"M\[\+15\.99\d*\]", "M(UniMod:35)", re.sub(r"C\[\+57\.02\d*\]", "C(UniMod:4)", r["peptide"]))
    if "[" in seq:
        continue
    z = int(r["charge"])
    key = f"{seq}/{z}"
    if key not in best or float(r["hyperscore"]) > best[key][0]:
        best[key] = (float(r["hyperscore"]), (float(r["calcmass"]) + z * 1.007276) / z, z, float(r["rt"]) * 60)
with open(sys.argv[2], "w") as f:
    f.write("precursor_id\tmz\tcharge\trt\n")
    for k, (_, mz, z, rt) in sorted(best.items()):
        f.write(f"{k}\t{mz:.4f}\t{z}\t{rt:.3f}\n")
print("queries:", len(best))
