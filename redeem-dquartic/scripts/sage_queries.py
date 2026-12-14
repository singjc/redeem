"""Sage results -> dquartic queries: targets at 1% spectrum q (entrapment `_p_target` excluded),
best PSM per modified precursor; RT in seconds, UniMod-style modifications.
Usage: sage_queries.py results.sage.tsv queries.tsv"""
import csv
import re
import sys

best = {}
for r in csv.DictReader(open(sys.argv[1]), delimiter="\t"):
    if r["label"] != "1" or float(r["spectrum_q"]) > 0.01 or "_p_target" in r["proteins"]:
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
