#!/usr/bin/env python3
"""Summarize joint step-sweep discovery.tsv files.
Usage: summarize_joint_eval.py runs/search_joint_<train>_steps_1 [more dirs ...]
If no dirs are given, all runs/search_*/discovery.tsv below the current directory are used.
"""
import csv, glob, os, re, sys, time

def rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))

def metrics(path):
    rs = [r for r in rows(path) if r.get("label") == "1" and float(r.get("spectrum_q", "1")) <= .01]
    pep = {}
    for r in rs:
        p = re.sub(r"[^A-Z]", "", re.sub(r"\[.*?\]", "", r.get("peptide", "")))
        if p:
            pep[p] = "_p_target" in r.get("proteins", "")
    ent = sum(pep.values())
    return len(pep), ent, ent / max(len(pep), 1), pep

def runtime(d):
    vals = []
    for p in glob.glob(os.path.join(d, "..", "..", "logs", "*.out")) + glob.glob("logs/*.out"):
        try:
            text = open(p, errors="replace").read()
        except OSError:
            continue
        for m in re.finditer(r"in ([0-9]+(?:\.[0-9]+)?)s", text):
            vals.append(float(m.group(1)))
    return max(vals) if vals else None

def step(d):
    m = re.search(r"(?:^|[_-])steps[_-](\d+)(?:$|[_-])", os.path.basename(d))
    if m: return int(m.group(1))
    try:
        for line in open(os.path.join(d, "deconvolve.log")):
            m = re.search(r"steps=(\d+)", line)
            if m: return int(m.group(1))
    except OSError: pass
    return None

def main():
    dirs = sys.argv[1:] or sorted(glob.glob("runs/search_*/"))
    print("steps\tpeptides_1pct\tentrapment_share\tmodel_only_peptides\tmodel_only_entrapment\truntime_s")
    baseline = {}
    found = []
    for d in dirs:
        p = d if d.endswith("discovery.tsv") else os.path.join(d, "discovery.tsv")
        if not os.path.isfile(p): continue
        n, e, share, pep = metrics(p)
        found.append((d, n, e, share, pep))
        if "direct" in d: baseline.update(pep)
    for d, n, e, share, pep in found:
        extra = {k:v for k,v in pep.items() if k not in baseline}
        rt = runtime(d)
        print(f"{step(d) if step(d) is not None else '?'}\t{n}\t{share:.4f}\t{len(extra)}\t{sum(extra.values()) / max(len(extra), 1):.4f}\t{rt if rt is not None else '?'}")

if __name__ == "__main__": main()
