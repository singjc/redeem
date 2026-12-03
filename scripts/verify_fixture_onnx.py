"""Verify ONNX artifact matches candle expected outputs on fixture inputs.
Usage: uv run --with onnxruntime --with numpy python scripts/verify_fixture_onnx.py <model.onnx> <expected_dir>
"""
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

SHAPES = {
    "atom_features": (1, 64, 24, 12), "adjacency": (1, 64, 24, 24), "atom_mask": (1, 64, 24),
    "residue_ids": (1, 64), "residue_mask": (1, 64),
}
U32 = {"residue_ids", "instrument_ids"}

model, root = sys.argv[1], Path(sys.argv[2])
sess = ort.InferenceSession(model, providers=["CPUExecutionProvider"])
worst = 0.0
lines = ["case_id\tmax_abs_rt\tmax_abs_ccs\tmax_abs_ms2"]
for case in sorted(p for p in root.iterdir() if p.is_dir()):
    feeds = {}
    for i in sess.get_inputs():
        a = np.fromfile(case / i.name, "<u4" if i.name in U32 else "<f4")
        feeds[i.name] = a.reshape(SHAPES.get(i.name, (1,)))
    rt, ccs, ms2 = sess.run(["rt", "ccs", "ms2"], feeds)
    d = [
        float(np.abs(rt.ravel() - np.fromfile(case / "rt_norm", "<f4")).max()),
        float(np.abs(ccs.ravel() - np.fromfile(case / "ccs_norm", "<f4")).max()),
        float(np.abs(ms2.ravel() - np.fromfile(case / "ms2", "<f4")).max()),
    ]
    worst = max(worst, *d)
    lines.append(f"{case.name}\t" + "\t".join(f"{x:.3e}" for x in d))
lines.append(f"worst\t{worst:.3e}")
(root / "onnx_vs_candle.tsv").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
sys.exit(0 if worst < 1e-4 else 1)
