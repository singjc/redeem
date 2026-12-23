"""OpenDIA precursors.tsv -> dquartic queries for one run: targets at 1% run q-value, apex RT
(seconds), m/z from the UniMod-annotated sequence.
Usage: opendia_queries.py precursors.tsv RUN queries.tsv"""
import csv
import re
import sys

MONO = dict(G=57.02146, A=71.03711, S=87.03203, P=97.05276, V=99.06841, T=101.04768, C=103.00919,
            L=113.08406, I=113.08406, N=114.04293, D=115.02694, Q=128.05858, K=128.09496,
            E=129.04259, M=131.04049, H=137.05891, F=147.06841, R=156.10111, Y=163.06333,
            W=186.07931, U=150.95364)
UNIMOD = {"1": 42.010565, "4": 57.021464, "7": 0.984016, "21": 79.966331, "35": 15.994915}
WATER, PROTON = 18.010565, 1.007276


def mass(seq):
    m = WATER + sum(UNIMOD[u] for u in re.findall(r"\(UniMod:(\d+)\)", seq))
    return m + sum(MONO[a] for a in re.sub(r"\(UniMod:\d+\)", "", seq).strip(".").replace("-", ""))


precursors, run, out = sys.argv[1:4]
best = {}
for r in csv.DictReader(open(precursors), delimiter="\t"):
    if r["run"] != run or r["decoy"] != "false" or float(r["run_q_value"]) > 0.01:
        continue
    try:
        z = int(r["charge"])
        key = f"{r['sequence']}/{z}"
        mz = (mass(r["sequence"]) + z * PROTON) / z
    except KeyError:
        continue  # unknown residue or modification
    q = float(r["run_q_value"])
    if key not in best or q < best[key][0]:
        best[key] = (q, mz, z, float(r["rt_apex"]))
with open(out, "w") as f:
    f.write("precursor_id\tmz\tcharge\trt\n")
    for k, (_, mz, z, rt) in sorted(best.items()):
        f.write(f"{k}\t{mz:.4f}\t{z}\t{rt:.3f}\n")
print(run, "queries:", len(best))
