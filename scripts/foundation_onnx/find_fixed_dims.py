#!/usr/bin/env python3
"""Audit ONNX graph for sequence-derived constants and static dimensions.

Usage: find_fixed_dims.py model.onnx
Reports constant values used by shape-sensitive operators and dimensions in
value_info, inputs, and outputs. Values that are common model widths are shown
but marked as ambiguous rather than treated as sequence dimensions.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
from pathlib import Path
import numpy as np
import onnx
from onnx import numpy_helper

OPS = {"Reshape", "Slice", "Expand", "Tile", "ConstantOfShape", "Range", "Split"}
SEQ_VALUES = {1, 2, 3, 4, 8, 16, 32, 60, 63, 64, 67, 68, 4096, 4624, 3969}

def prefix(name: str) -> str:
    bits = name.split(".")
    return ".".join(bits[:2]) if len(bits) > 1 else bits[0]

def tensor_values(t):
    try:
        a = numpy_helper.to_array(t)
        return a.reshape(-1).tolist()
    except Exception:
        return []

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", type=Path)
    args = ap.parse_args()
    m = onnx.load(args.model)
    const = {x.name: tensor_values(x) for x in m.graph.initializer}
    for n in m.graph.node:
        if n.op_type == "Constant":
            for a in n.attribute:
                if a.name == "value":
                    const[n.output[0]] = tensor_values(a.t)
    groups = defaultdict(list)
    for n in m.graph.node:
        if n.op_type not in OPS:
            continue
        vals = []
        for inp in n.input:
            vals.extend(const.get(inp, []))
        if n.op_type == "Split":
            for a in n.attribute:
                if a.name == "split": vals.extend(a.ints)
        hits = [v for v in vals if int(v) in SEQ_VALUES]
        if hits:
            groups[prefix(n.name or n.output[0])].append(
                f"{n.op_type:16} {n.name or '<unnamed>'} inputs={list(n.input)} values={hits}")
    print("== shape-sensitive constants ==")
    for g in sorted(groups):
        print(f"[{g}]")
        for line in groups[g]: print("  " + line)
    print("\n== graph dimensions ==")
    for vi in list(m.graph.input) + list(m.graph.value_info) + list(m.graph.output):
        dims = []
        for d in vi.type.tensor_type.shape.dim:
            if d.HasField("dim_value"):
                dims.append(str(d.dim_value))
            elif d.HasField("dim_param"):
                dims.append(d.dim_param)
            else: dims.append("?")
        hits = [d for d in dims if d.isdigit() and int(d) in SEQ_VALUES]
        if hits:
            print(f"{vi.name}: [{', '.join(dims)}] seq_like={hits}")
    print("\n== initializer histogram of sequence-like values ==")
    hist = defaultdict(list)
    for name, vals in const.items():
        hits = sorted(set(int(v) for v in vals if int(v) in SEQ_VALUES))
        if hits: hist[tuple(hits)].append(name)
    for vals, names in sorted(hist.items()):
        print(f"values={list(vals)} count={len(names)}")
        for name in names[:30]: print("  ", name)
        if len(names) > 30: print("  ...")

if __name__ == "__main__": main()
