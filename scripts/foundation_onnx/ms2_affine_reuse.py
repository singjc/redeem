#!/usr/bin/env python3
"""Fail-closed MS2 affine task reuse transformation.

Splits the fused [left, right, expanded task] projection into a cleavage-local
base projection plus a peptide-local task projection. The source model is never
modified. Only the base-only variant is emitted.
"""
from __future__ import annotations
import argparse, copy, json, pathlib
import numpy as np
import onnx
from onnx import helper, numpy_helper

TARGET = "ms2_composed.gemm_64"
WEIGHT = "heads.ms2.hidden.weight"
BIAS = "heads.ms2.hidden.bias"

def _attrs(node):
    return {a.name: helper.get_attribute_value(a) for a in node.attribute}

def _producer(nodes):
    return {o: n for n in nodes for o in n.output if o}

def _init_map(graph):
    return {x.name: numpy_helper.to_array(x) for x in graph.initializer}

def _const(graph, name, value):
    graph.initializer.append(numpy_helper.from_array(np.asarray(value), name))

def _validate(m):
    nodes = list(m.graph.node); prod = _producer(nodes); init = _init_map(m.graph)
    gs = [n for n in nodes if n.name == TARGET]
    if len(gs) != 1: raise ValueError(f"expected exactly one {TARGET}, found {len(gs)}")
    gemm = gs[0]; at = _attrs(gemm)
    if gemm.op_type != "Gemm" or at.get("transB") != 1 or len(gemm.input) != 3:
        raise ValueError("target is not the expected 3-input transB=1 Gemm")
    if gemm.input[1] != WEIGHT or gemm.input[2] != BIAS:
        raise ValueError(f"unexpected Gemm initializers: {list(gemm.input)}")
    if init.get(WEIGHT, np.empty(0)).shape != (640, 960) or init.get(BIAS, np.empty(0)).shape != (640,):
        raise ValueError("unexpected MS2 hidden initializer shapes")
    reshape = prod.get(gemm.input[0]);
    if not reshape or reshape.op_type != "Reshape": raise ValueError("Gemm input is not Reshape")
    concat = prod.get(reshape.input[0]);
    if not concat or concat.op_type != "Concat" or len(concat.input) != 3 or _attrs(concat).get("axis") != 2:
        raise ValueError("Gemm input is not the expected 3-way axis-2 Concat")
    task_broadcast = prod.get(concat.input[2]);
    if not task_broadcast or task_broadcast.op_type != "Expand": raise ValueError("task input is not produced by Expand")
    task = task_broadcast.input[0]
    task_node = prod.get(task)
    if not task_node or task_node.op_type not in {"Unsqueeze", "Squeeze", "Identity"}:
        raise ValueError("task Expand source is not a recognizable unexpanded task tensor")
    if len(concat.input) != 3: raise ValueError("Concat must have exactly 3 inputs")
    left, right = concat.input[:2]
    return gemm, reshape, concat, task_broadcast, task, left, right

def transform(source):
    m = copy.deepcopy(source)
    gemm, reshape, concat, expand, task, left, right = _validate(m)
    nodes = list(m.graph.node)
    weight = _init_map(m.graph)[WEIGHT]; bias = _init_map(m.graph)[BIAS]
    prefix = "ms2_affine_reuse"
    wlr, wt = weight[:, :640], weight[:, 640:]
    names = {x.name for x in m.graph.initializer}
    def unique(x):
        y=x
        while y in names: y += "_1"
        names.add(y); return y
    wlr_n, wt_n, bias_n = (unique(prefix+z) for z in (".wlr", ".wt", ".bias"))
    _const(m.graph, wlr_n, wlr.T.astype(np.float32)); _const(m.graph, wt_n, wt.T.astype(np.float32)); _const(m.graph, bias_n, bias.astype(np.float32))
    base3 = prefix+".base3"; base2 = prefix+".base2"; task2 = prefix+".task2"; summed = prefix+".summed"; flat = prefix+".flat"
    flat_shape = unique(prefix+".flat_shape")
    _const(m.graph, flat_shape, np.asarray([-1, 640], dtype=np.int64))
    new = [
        helper.make_node("Concat", [left, right], [base3], name=prefix+".concat", axis=2),
        helper.make_node("MatMul", [base3, wlr_n], [base2], name=prefix+".base_matmul"),
        helper.make_node("MatMul", [task, wt_n], [task2], name=prefix+".task_matmul"),
        helper.make_node("Add", [base2, task2], [summed], name=prefix+".add_task"),
        helper.make_node("Add", [summed, bias_n], [flat], name=prefix+".add_bias"),
        helper.make_node("Reshape", [flat, flat_shape], [gemm.output[0]], name=prefix+".reshape"),
    ]
    remove={gemm.name, reshape.name, concat.name}
    kept=[n for n in nodes if n.name not in remove]
    idx=min(i for i,n in enumerate(kept) if n.name==expand.name) if expand.name in {n.name for n in kept} else len(kept)
    kept[idx:idx]=new
    m.graph.ClearField("node"); m.graph.node.extend(kept)
    m.graph.ClearField("value_info")
    # Prune dead initializers while retaining all graph-reachable constants.
    needed={x.name for x in m.graph.output}
    changed=True
    while changed:
        changed=False
        for n in reversed(m.graph.node):
            if any(o in needed for o in n.output):
                for x in n.input:
                    if x and x not in needed: needed.add(x); changed=True
    used={x for n in m.graph.node for x in n.input} | {x.name for x in m.graph.input}
    all_init={x.name:x for x in list(source.graph.initializer)+list(m.graph.initializer)}
    m.graph.ClearField("initializer"); m.graph.initializer.extend([x for x in all_init.values() if x.name in used or x.name in {wlr_n,wt_n,bias_n,flat_shape}])
    onnx.checker.check_model(m)
    return m, {"target":TARGET,"variant":"base_only","left":left,"right":right,"task_unexpanded":task,"weight_shape":list(weight.shape),"split_shapes":{"wlr":list(wlr.shape),"wt":list(wt.shape)},"removed_nodes":3}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("model",type=pathlib.Path); ap.add_argument("--out-dir",type=pathlib.Path,required=True)
    a=ap.parse_args(); a.out_dir.mkdir(parents=True,exist_ok=False)
    src=onnx.load(str(a.model),load_external_data=True); out, info=transform(src)
    p=a.out_dir/"ms2_affine_reuse_base_only.onnx"; onnx.save(out,str(p))
    report={"source":str(a.model),"artifact":str(p),"info":info,"outputs":[x.name for x in out.graph.output],"inputs":[x.name for x in out.graph.input]}
    (a.out_dir/"report.json").write_text(json.dumps(report,indent=2)+"\n"); print(json.dumps(report,indent=2))
if __name__=="__main__": main()
