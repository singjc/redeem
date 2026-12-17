#!/usr/bin/env python3
"""Int8 quantization of a Foundation ONNX export, and its fidelity/batch-invariance report.

  foundation_int8.py quantize fp32.onnx int8.onnx --mode dynamic|static [--calib expected_dir]
                    [--scope backbone|all]
  foundation_int8.py check int8.onnx expected_dir [--batch 16]
  foundation_int8.py rebase int8.onnx expected_dir out_dir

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


# Layers reading raw featurizer values (atom features, relative positions). Quantizing their
# inputs lets a 1-ulp featurizer difference (C++ vs Rust float math) flip an int8 step.
RAW_INPUT_LAYERS = {
    "public_residue.atom_residue.atom_input.gemm_1",
    "public_residue.atom_residue.graph_to_residue.gemm_11",
    "encoder_backbone.post_encoder.pair_chain.init.gemm_18",
    "encoder_backbone.post_encoder.pair_chain.init.gemm_20",
    "encoder_backbone.post_encoder.pair_chain.init.gemm_52",
}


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


def finite(*xs):
    return all(np.all(np.isfinite(np.asarray(x, dtype=np.float64))) for x in xs)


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
                 and (a.scope == "all" or n.name.startswith(("encoder_backbone", "public_residue")))
                 and not (a.fp32_inputs and n.name in RAW_INPUT_LAYERS)]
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
    nonfinite = set()
    for name, n, _, (rt, ccs, ms2) in cs:
        g = alone[name]
        if not finite(*g, rt, ccs, ms2[: n - 1]):
            nonfinite.add(name)
            continue
        fid["rt"].append(abs(g[0] - rt) * rt_sd)
        fid["ccs"].append(abs(g[1] - ccs) * ccs_sd)
        fid["ms2"].append(float(np.max(np.abs(g[2] - ms2[: n - 1]))))
    # Padding sensitivity: each peptide alone at its own length is the reference; rerun it
    # alone at full length, in length-bucketed batches and in one mixed-length batch. Static
    # scales make batch mates irrelevant, but padding can move an fp32 value by ~1e-7 across a
    # quantization boundary, flipping one int8 step for an occasional peptide.
    inv = {"rt": 0.0, "ccs": 0.0, "ms2": 0.0}
    moved, runs = set(), 0
    order = sorted(cs, key=lambda c: c[1])
    groups = [order[i:i + a.batch] for i in range(0, len(order), a.batch)]
    groups.append(cs[:: max(1, len(cs) // a.batch)][: a.batch])  # one mixed-length batch
    full = [(c, s.run(["rt", "ccs", "ms2"], c[2])) for c in cs]
    results = [(c, (o[0][0, 0], o[1][0, 0], o[2][0, : c[1] - 1])) for c, o in full]
    for chunk in groups:
        results += list(zip(chunk, batched(s, chunk)))
    for c, g in results:
        ref = alone[c[0]]
        runs += 1
        if not finite(*g, *ref):
            nonfinite.add(c[0])
            moved.add(c[0])
            continue
        d = (abs(g[0] - ref[0]), abs(g[1] - ref[1]), float(np.max(np.abs(g[2] - ref[2]))))
        inv["rt"] = max(inv["rt"], d[0] * rt_sd)
        inv["ccs"] = max(inv["ccs"], d[1] * ccs_sd)
        inv["ms2"] = max(inv["ms2"], d[2])
        if max(d) > 1e-4:
            moved.add(c[0])
    unit = {"rt": "min", "ccs": "A2", "ms2": ""} if man.exists() else {"rt": "", "ccs": "", "ms2": ""}
    print(f"cases={len(cs)}")
    for k in ("rt", "ccs", "ms2"):
        v = np.array(fid[k] or [np.nan])
        print(f"fidelity_vs_candle {k}: mean={v.mean():.3g} p95={np.percentile(v, 95):.3g} "
              f"max={v.max():.3g} {unit[k]}")
    frac = len(moved) / len(cs)
    print(f"padding_sensitivity peptides_moved={len(moved)}/{len(cs)} ({frac:.1%}) over {runs} runs, "
          "worst " + " ".join(f"{k}={inv[k]:.3g}{unit[k]}" for k in inv))
    if nonfinite:
        raise SystemExit(f"FAIL: nonfinite outputs for {len(nonfinite)} peptides: "
                         + ", ".join(sorted(nonfinite)[:10]))
    if a.max_moved is not None and frac > a.max_moved:
        raise SystemExit(f"FAIL: {frac:.1%} of peptides move with padding (limit {a.max_moved:.1%})")


def rebase(a):
    """Copy a candle fixture dir, replacing its outputs with this model's own outputs.

    RT, CCS and the valid MS2 cleavages come from each peptide alone at its own length (how
    length-bucketing consumers run it); padded MS2 rows keep the full-length run's values.

    Downstream parity tests (OpenMS, Andes) then check that their featurization + ORT reproduce
    the int8 artifact exactly; fidelity to candle is reported separately by `check`.
    """
    import shutil

    s = session(a.model)
    src, dst = Path(a.expected), Path(a.output)
    shutil.copytree(src, dst)
    man = json.loads((Path(a.model).parent / "manifest.json").read_text())["target_normalization"]
    rows = {}
    for name, n, full, _ in cases(src, s.get_inputs()):
        ms2 = s.run(["ms2"], full)[0]
        rt, ccs, own = s.run(["rt", "ccs", "ms2"], crop(full, n))
        ms2[0, : n - 1] = own[0]
        d = dst / name
        np.float32(rt[0, 0]).tofile(d / "rt_norm")
        np.float32(ccs[0, 0]).tofile(d / "ccs_norm")
        ms2[0].astype(np.float32).tofile(d / "ms2")
        with open(d / "ms2.tsv", "w") as f:
            f.write("cleavage\tchannel\tintensity\n")
            for k in range(ms2.shape[1]):
                for c in range(ms2.shape[2]):
                    f.write(f"{k}\t{c}\t{ms2[0, k, c]:.7e}\n")
        rows[name] = (rt[0, 0], ccs[0, 0], ms2.shape[1:])
    tsv = dst / "expected.tsv"
    if tsv.exists():
        lines = tsv.read_text().splitlines()
        out = [lines[0]]
        for line in lines[1:]:
            f = line.split("\t")
            rt, ccs, shape = rows[f[0]]
            out.append("\t".join([f[0], f"{rt * man['rt']['standard_deviation'] + man['rt']['mean']:.7e}",
                                   f"{ccs * man['ccs']['standard_deviation'] + man['ccs']['mean']:.7e}",
                                   f"{rt:.7e}", f"{ccs:.7e}", f"{shape[0]}x{shape[1]}"]))
        tsv.write_text("\n".join(out) + "\n")
    print(f"rebased {len(rows)} cases into {dst}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("quantize")
    q.add_argument("model")
    q.add_argument("output")
    q.add_argument("--mode", choices=["dynamic", "static"], default="dynamic")
    q.add_argument("--calib", help="expected_dir with calibration cases (static mode)")
    q.add_argument("--scope", choices=["backbone", "all"], default="backbone")
    q.add_argument("--fp32-inputs", action="store_true",
                   help="keep the layers reading raw featurizer values in fp32")
    c = sub.add_parser("check")
    c.add_argument("model")
    c.add_argument("expected")
    c.add_argument("--batch", type=int, default=16)
    c.add_argument("--max-moved", type=float, help="fail if more peptides move with padding")
    r = sub.add_parser("rebase")
    r.add_argument("model")
    r.add_argument("expected")
    r.add_argument("output")
    a = ap.parse_args()
    if a.cmd == "quantize" and a.mode == "static" and not a.calib:
        ap.error("--calib is required for static mode")
    {"quantize": quantize, "check": check, "rebase": rebase}[a.cmd](a)


if __name__ == "__main__":
    main()
