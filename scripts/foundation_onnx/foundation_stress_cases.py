#!/usr/bin/env python3
"""Generate a stress cases.tsv for Foundation ONNX-vs-candle parity.

Usage: foundation_stress_cases.py out.tsv [--n 160] [--seed 7] [--vocab 2000]
Covers lengths 2..64 (always including 2, 7, 30, 63, 64), fixed and variable
mods (Cys carbamidomethyl, Met oxidation, S/T/Y phospho, N-term acetyl, open
mass), charges 1..6, NCE 20..40, every kind of instrument id (unknown, untrained
alias, trained, last id) and missing-metadata flags.
"""
import argparse
import random

AA = "ACDEFGHIKLMNPQRSTVWY"
MODS = {"C": ("UniMod:4", 57.021465), "M": ("UniMod:35", 15.994915),
        "S": ("UniMod:21", 79.966331), "T": ("UniMod:21", 79.966331),
        "Y": ("UniMod:21", 79.966331)}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=160)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--vocab", type=int, default=2000)
    a = ap.parse_args()
    if a.n < 5:
        ap.error("--n must be at least 5 (the fixed boundary lengths 2, 7, 30, 63, 64)")
    if a.vocab < 3:
        ap.error("--vocab must be at least 3 (unknown, untrained alias and one trained id)")
    r = random.Random(a.seed)
    lengths = [2, 7, 30, 63, 64] + [r.randint(2, 64) for _ in range(a.n - 5)]
    rows = ["case_id\tsequence\tmodifications\tcharge\tcharge_present\tprecursor_mz\t"
            "precursor_mz_present\tnce\tnce_present\tinstrument_id\tinstrument_present"]
    for i, n in enumerate(lengths):
        seq = "".join(r.choice(AA) for _ in range(n))
        mods = []
        if r.random() < 0.2:
            mods.append("N-term:UniMod:1:42.010565")
        for p, aa in enumerate(seq):  # residue indices are 0-based
            if aa in MODS and r.random() < (0.9 if aa == "C" else 0.3):
                u, m = MODS[aa]
                mods.append(f"{p}:{u}:{m:.6f}")
        if r.random() < 0.05:
            mods.append(f"{r.randint(0, n - 1)}:mass:{r.uniform(-20, 300):.6f}")
        z = r.randint(1, 6)
        zp = 0.0 if r.random() < 0.1 else 1.0
        mz = r.uniform(300, 1800)
        mzp = 0.0 if r.random() < 0.1 else 1.0
        nce = r.uniform(20, 40)
        ncep = 0.0 if r.random() < 0.15 else 1.0
        inst = r.choice([0, 1, a.vocab - 1, r.randint(2, a.vocab - 1), r.randint(2, min(60, a.vocab - 1))])
        # id 0 is the unknown context: set_context encodes it as absent.
        instp = 0.0 if inst == 0 or r.random() < 0.15 else 1.0
        inst = inst if instp else 0
        rows.append(f"stress_{i:03d}_len{n}\t{seq}\t{';'.join(mods)}\t"
                    f"{z if zp else 0:.1f}\t{zp:.1f}\t{mz if mzp else 0:.6f}\t{mzp:.1f}\t"
                    f"{nce if ncep else 0:.1f}\t{ncep:.1f}\t{inst}\t{instp:.1f}")
    open(a.out, "w").write("\n".join(rows) + "\n")

if __name__ == "__main__":
    main()
