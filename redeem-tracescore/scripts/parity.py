#!/usr/bin/env python3
"""Parity check: candle outputs vs ONNX Runtime on the exported TraceScore graph.

Usage: parity.py DIR   (DIR holds tracescore.onnx, in.*.f32 and out.*.f32 from the end-to-end test)
Exits 1 if the max absolute logit or embedding difference exceeds 1e-3.
"""
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

d = Path(sys.argv[1])
sess = ort.InferenceSession(str(d / "tracescore.onnx"), providers=["CPUExecutionProvider"])
side = json.loads((d / "tracescore.onnx.json").read_text())
k, r, e = len(side["scalars"]), len(side["run"]), side["embedding"]
shapes = {"frag": (12, 32, 8), "ms1": (3, 32), "fmeta": (12, 5), "scalars": (k,), "run": (r,)}
feeds = {}
for name, shape in shapes.items():
    a = np.fromfile(d / f"in.{name}.f32", dtype="<f4")
    feeds[name] = a.reshape((-1,) + shape)
for i in sess.get_inputs():
    print("input", i.name, i.shape)
for o in sess.get_outputs():
    print("output", o.name, o.shape)
logit, emb = sess.run(["logit", "embedding"], feeds)
ref_l = np.fromfile(d / "out.logit.f32", dtype="<f4")
ref_e = np.fromfile(d / "out.embedding.f32", dtype="<f4").reshape(-1, e)
dl, de = np.abs(logit - ref_l).max(), np.abs(emb - ref_e).max()
print(f"batch {len(ref_l)}  max |logit diff| {dl:.2e}  max |embedding diff| {de:.2e}  logit range [{ref_l.min():.2f}, {ref_l.max():.2f}]")
# Batch 1 must work too (only the batch dimension is symbolic).
one = sess.run(["logit"], {n: v[:1] for n, v in feeds.items()})[0]
print(f"batch-1 diff {abs(one[0] - ref_l[0]):.2e}")
sys.exit(0 if max(dl, de) < 1e-3 else 1)
