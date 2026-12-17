#!/usr/bin/env python3
"""Int8 quantization of a Foundation ONNX export, and its fidelity/batch-invariance report.

  foundation_int8.py quantize fp32.onnx int8.onnx --mode dynamic|static [--calib expected_dir]
                    [--scope backbone|all]
  foundation_int8.py check int8.onnx expected_dir [--batch 16]

`dynamic`: int8 weights, activations quantized per tensor at run time. Fast, but the activation
scale is taken over the whole batch, so a peptide's output depends slightly on its batch mates.
`static`: int8 weights (per channel) and activation scales fixed from calibration cases (QDQ), so
outputs do not depend on batch composition.

`check` compares the int8 model with the candle reference of every `foundation_fixture_expected`
case (fidelity) and with itself alone vs in length-bucketed and mixed-length batches (batch
invariance). RT/CCS are reported in native units (minutes, A^2) using `manifest.json` next to the
model when present, MS2 as absolute intensity difference on valid cleavages.
"""
import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import onnxruntime as ort
from foundation_length_invariance import crop, load_case
from foundation_stress_parity import pad_to


def session(path, threads=1):
    so = ort.SessionOptions()
    so.log_severity_level = 3
    so.intra_op_num_threads = threads
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def cases(expected, inputs):
    out = []
    for d in sorted(x for x in Path(expected).iterdir() if x.is_dir()):
        full = load_case(d, inputs)
        n = max(2, int(full["residue_mask"].sum()))
        ref = (np.fromfile(d / "rt_norm", np.float32)[0], np.fromfile(d / "ccs_norm", np.float32)[0],
               np.fromfile(d / "ms2", np.float32).reshape(-1, 8))
        out.append((d.name, n, full, ref))
    if not out:
        raise SystemExit(f"no cases in {expected}")
    return out


def batched(s, chunk):
    """Run `chunk` of (name, n, full, ref) as one batch padded to its longest member."""
    L = max(c[1] for c in chunk)
    feed = {k: np.concatenate([pad_to(crop(c[2], c[1])[k], k, L) for c in chunk]) for k in chunk[0][2]}
    rt, ccs, ms2 = s.run(["rt", "ccs", "ms2"], feed)
    return [(rt[j, 0], ccs[j, 0], ms2[j, : c[1] - 1]) for j, c in enumerate(chunk)]


def quantize(a):
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from onnxruntime.quantization.shape_inference import quant_pre_process

    with tempfile.TemporaryDirectory() as tmp:
        pre = Path(tmp) / "pre.onnx"
        quant_pre_process(a.model, str(pre), skip_symbolic_shape=True)
        # `backbone`: only the shared encoder (atom graph + residue-pair stack, most of the time);
        # the RT/CCS/MS2 heads stay fp32.
        import onnx
        nodes = [n.name for n in onnx.load(str(pre)).graph.node if n.op_type in ("MatMul", "Gemm")
                 and (a.scope == "all" or n.name.startswith(("encoder_backbone", "public_residue")))]
        if a.mode == "dynamic":
            quantize_dynamic(str(pre), a.output, weight_type=QuantType.QInt8,
                             op_types_to_quantize=["MatMul", "Gemm"], nodes_to_quantize=nodes)
        else:
            from onnxruntime.quantization import CalibrationDataReader, QuantFormat, quantize_static

            s = session(a.model)
            cal = cases(a.calib, s.get_inputs())

            class Reader(CalibrationDataReader):
                def __init__(self):
                    self.it = iter([{k: v for k, v in crop(c[2], c[1]).items()} for c in cal])

                def get_next(self):
                    return next(self.it, None)

            quantize_static(str(pre), a.output, Reader(), quant_format=QuantFormat.QDQ,
                            activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                            per_channel=True, op_types_to_quantize=["MatMul", "Gemm"],
                            nodes_to_quantize=nodes)
    print(f"wrote {a.output} ({Path(a.output).stat().st_size / 1e6:.1f} MB)")


def check(a):
    s = session(a.model)
    cs = cases(a.expected, s.get_inputs())
    man = Path(a.model).parent / "manifest.json"
    rt_sd = ccs_sd = 1.0
    if man.exists():
        tn = json.loads(man.read_text())["target_normalization"]
        rt_sd, ccs_sd = tn["rt"]["standard_deviation"], tn["ccs"]["standard_deviation"]
    alone = {c[0]: batched(s, [c])[0] for c in cs}
    fid = {"rt": [], "ccs": [], "ms2": []}
    for name, n, _, (rt, ccs, ms2) in cs:
        g = alone[name]
        fid["rt"].append(abs(g[0] - rt) * rt_sd)
        fid["ccs"].append(abs(g[1] - ccs) * ccs_sd)
        fid["ms2"].append(float(np.max(np.abs(g[2] - ms2[: n - 1]))))
    inv = {"rt": 0.0, "ccs": 0.0, "ms2": 0.0}
    order = sorted(cs, key=lambda c: c[1])
    groups = [order[i:i + a.batch] for i in range(0, len(order), a.batch)]
    groups.append(cs[:: max(1, len(cs) // a.batch)][: a.batch])  # one mixed-length batch
    for chunk in groups:
        for c, g in zip(chunk, batched(s, chunk)):
            ref = alone[c[0]]
            inv["rt"] = max(inv["rt"], abs(g[0] - ref[0]) * rt_sd)
            inv["ccs"] = max(inv["ccs"], abs(g[1] - ref[1]) * ccs_sd)
            inv["ms2"] = max(inv["ms2"], float(np.max(np.abs(g[2] - ref[2]))))
    unit = {"rt": "min", "ccs": "A2", "ms2": ""} if man.exists() else {"rt": "", "ccs": "", "ms2": ""}
    print(f"cases={len(cs)}")
    for k in ("rt", "ccs", "ms2"):
        v = np.array(fid[k])
        print(f"fidelity_vs_candle {k}: mean={v.mean():.3g} p95={np.percentile(v, 95):.3g} "
              f"max={v.max():.3g} {unit[k]}")
    print("batch_invariance " + " ".join(f"{k}={inv[k]:.3g}{unit[k]}" for k in inv))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("quantize")
    q.add_argument("model")
    q.add_argument("output")
    q.add_argument("--mode", choices=["dynamic", "static"], default="dynamic")
    q.add_argument("--calib", help="expected_dir with calibration cases (static mode)")
    q.add_argument("--scope", choices=["backbone", "all"], default="backbone")
    c = sub.add_parser("check")
    c.add_argument("model")
    c.add_argument("expected")
    c.add_argument("--batch", type=int, default=16)
    a = ap.parse_args()
    if a.cmd == "quantize" and a.mode == "static" and not a.calib:
        ap.error("--calib is required for static mode")
    {"quantize": quantize, "check": check}[a.cmd](a)


if __name__ == "__main__":
    main()
