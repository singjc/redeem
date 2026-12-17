#!/usr/bin/env python3
"""ORT-vs-candle parity on many fixture cases, cropped and batched like deployments.

Usage: foundation_stress_parity.py model.onnx expected_dir [--batch 16] [--tol 1e-4]
Each candle case (written at max length by foundation_fixture_expected) is cropped
to its true residue count. Cases are sorted by length, grouped into batches, padded
to the batch max (dynamic L) and run once; RT, CCS and MS2 on valid cleavages must
match candle within --tol. Also reruns each case alone at max length.
"""
import argparse
from pathlib import Path
import numpy as np
import onnxruntime as ort
from foundation_length_invariance import SEQ_INPUTS, crop, load_case

def pad_to(x, name, n):
    if name not in SEQ_INPUTS or x.shape[1] == n:
        return x
    pad = [(0, 0)] * x.ndim
    pad[1] = (0, n - x.shape[1])
    return np.pad(x, pad)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("expected")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--tol", type=float, default=1e-4)
    a = ap.parse_args()
    so = ort.SessionOptions(); so.log_severity_level = 3
    s = ort.InferenceSession(a.model, so, providers=["CPUExecutionProvider"])
    inputs = s.get_inputs(); outs = [o.name for o in s.get_outputs()]
    cases = []
    for d in sorted(x for x in Path(a.expected).iterdir() if x.is_dir()):
        full = load_case(d, inputs)
        n = max(2, int(full["residue_mask"].sum()))
        rt = np.fromfile(d / "rt_norm", np.float32)[0]
        ccs = np.fromfile(d / "ccs_norm", np.float32)[0]
        ms2 = np.fromfile(d / "ms2", np.float32).reshape(-1, 8)
        cases.append((d.name, n, full, rt, ccs, ms2))
    if not cases:
        raise SystemExit("no cases")
    worst = {"rt": 0.0, "ccs": 0.0, "ms2": 0.0}
    fails = []

    def check(name, n, got_rt, got_ccs, got_ms2, rt, ccs, ms2, mode):
        vals = (got_rt, got_ccs, got_ms2[:n - 1], rt, ccs, ms2[:n - 1])
        if not all(np.all(np.isfinite(v)) for v in vals):
            fails.append(f"{mode} {name} len={n} nonfinite prediction or reference")
            return
        d = {"rt": abs(float(got_rt) - rt), "ccs": abs(float(got_ccs) - ccs),
             "ms2": float(np.max(np.abs(got_ms2[:n - 1] - ms2[:n - 1])))}
        for k, v in d.items():
            worst[k] = max(worst[k], v)
        if max(d.values()) > a.tol:
            fails.append(f"{mode} {name} len={n} " + " ".join(f"{k}={v:.2e}" for k, v in d.items()))

    # 1) each case alone at full (max) length
    for name, n, full, rt, ccs, ms2 in cases:
        g = s.run(outs, full)
        check(name, n, g[0][0, 0], g[1][0, 0], g[2][0], rt, ccs, ms2, "full")
    # 2) length-sorted mixed batches padded to batch max
    order = sorted(cases, key=lambda c: c[1])
    nb = 0
    for i in range(0, len(order), a.batch):
        chunk = order[i:i + a.batch]
        L = max(c[1] for c in chunk)
        feed = {k: np.concatenate([pad_to(crop(c[2], c[1])[k], k, L) for c in chunk])
                for k in chunk[0][2]}
        g = s.run(outs, feed)
        assert g[2].shape[1] == L - 1, g[2].shape
        for j, (name, n, _, rt, ccs, ms2) in enumerate(chunk):
            check(name, n, g[0][j, 0], g[1][j, 0], g[2][j], rt, ccs, ms2, f"batch{nb}(L={L})")
        nb += 1
    # 3) one shuffled batch spanning all lengths (worst-case padding)
    mix = cases[:: max(1, len(cases) // a.batch)][: a.batch]
    L = max(c[1] for c in mix)
    feed = {k: np.concatenate([pad_to(crop(c[2], c[1])[k], k, L) for c in mix]) for k in mix[0][2]}
    g = s.run(outs, feed)
    for j, (name, n, _, rt, ccs, ms2) in enumerate(mix):
        check(name, n, g[0][j, 0], g[1][j, 0], g[2][j], rt, ccs, ms2, f"mixed(L={L})")
    lens = sorted(c[1] for c in cases)
    print(f"cases={len(cases)} lengths={lens[0]}..{lens[-1]} batches={nb} "
          f"worst rt={worst['rt']:.2e} ccs={worst['ccs']:.2e} ms2={worst['ms2']:.2e}")
    if fails:
        print("\n".join(fails[:20]))
        raise SystemExit(f"FAIL: {len(fails)} comparisons above {a.tol}")
    print("stress parity ok")

if __name__ == "__main__":
    main()
