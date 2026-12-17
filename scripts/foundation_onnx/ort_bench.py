#!/usr/bin/env python3
"""Benchmark and parity-check a Foundation forward ONNX artifact with ONNX Runtime.

Usage: ort_bench.py model.onnx expected_dir [--threads N] [--batches 1,32,256] [--tol 1e-4]

expected_dir holds per-case folders written by `foundation_fixture_expected` (raw
little-endian tensors plus rt_norm/ccs_norm/ms2). Parity is checked when the case
outputs exist; timing replicates the cases to fill each batch size. With --tol, exits
nonzero if any full-precision parity difference exceeds it or is nonfinite.
"""
import argparse, pathlib, time
import numpy as np
import onnxruntime as ort

U32 = {"residue_ids", "instrument_ids"}


def load_case(case, inputs):
    feeds = {}
    rank_tail = {
        "atom_features": [24, 12], "adjacency": [24, 24], "atom_mask": [24],
        "residue_ids": [], "residue_mask": [],
    }
    for i in inputs:
        dt = np.uint32 if i.name in U32 else np.float32
        arr = np.fromfile(case / i.name, dtype=dt)
        tail = rank_tail.get(i.name)
        if tail is not None:
            width = int(np.prod(tail)) if tail else 1
            arr = arr.reshape([1, arr.size // width] + tail)
        else:
            arr = arr.reshape([1, -1]) if arr.size > 1 else arr.reshape(1)
        feeds[i.name] = arr
    return feeds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("expected")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--batches", default="1,32,256")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--tol", type=float, default=None)
    a = ap.parse_args()

    so = ort.SessionOptions()
    so.intra_op_num_threads = a.threads
    so.inter_op_num_threads = 1
    so.log_severity_level = 3
    s = ort.InferenceSession(a.model, so, providers=["CPUExecutionProvider"])
    inputs = s.get_inputs()
    outs = [o.name for o in s.get_outputs()]
    cases = sorted(p for p in pathlib.Path(a.expected).iterdir() if p.is_dir())
    feeds_all = [load_case(c, inputs) for c in cases]

    print(f"model={a.model} threads={a.threads}")
    worst, checked = 0.0, 0
    for c, f in zip(cases, feeds_all):
        rt, ccs, ms2 = s.run(outs, f)
        ref = {k: c / k for k in ("rt_norm", "ccs_norm", "ms2")}
        if all(p.exists() for p in ref.values()):
            ert = np.fromfile(ref["rt_norm"], np.float32)
            eccs = np.fromfile(ref["ccs_norm"], np.float32)
            ems2 = np.fromfile(ref["ms2"], np.float32).reshape(ms2.shape)
            d = (abs(float(rt.ravel()[0]) - float(ert[0])), abs(float(ccs.ravel()[0]) - float(eccs[0])),
                 float(np.abs(ms2 - ems2).max()))
            worst = max(worst, *d) if all(np.isfinite(d)) else float("nan")
            checked += 1
            print(f"  parity {c.name:34s} |drt|={d[0]:.2e} |dccs|={d[1]:.2e} max|dms2|={d[2]:.2e}")
    if a.tol is not None:
        # Gate on full precision, not the rounded report above.
        if not checked or not worst <= a.tol:
            raise SystemExit(f"parity FAIL: {checked} cases, worst {worst!r} (tol {a.tol})")
        print(f"  parity ok: {checked} cases, worst {worst!r} <= {a.tol}")

    for b in [int(x) for x in a.batches.split(",")]:
        feeds = {k: np.concatenate([feeds_all[i % len(feeds_all)][k] for i in range(b)])
                 for k in feeds_all[0]}
        s.run(outs, feeds)  # warmup
        t = []
        for _ in range(a.reps):
            t0 = time.perf_counter(); s.run(outs, feeds); t.append(time.perf_counter() - t0)
        best = min(t)
        print(f"  batch={b:4d} total={best*1e3:9.1f} ms  per_peptide={best/b*1e3:8.2f} ms  "
              f"throughput={b/best:8.1f} pep/s")


if __name__ == "__main__":
    main()
