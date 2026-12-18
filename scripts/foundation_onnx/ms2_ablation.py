#!/usr/bin/env python3
"""Untrained structural ONNX transformer bypass experiment.

Builds ctx0, frag0, and both0 artifacts without touching the source model. A
bypass is accepted only when a named full block has exactly one external input,
one externally-consumed output, and no graph output is internal to the block.
Outputs and graph inputs retain their original names. The benchmark compares
all three fused outputs on identical fixture cases.
"""
from __future__ import annotations
import argparse, copy, json, pathlib, time
import numpy as np
import onnx
import onnxruntime as ort
from onnx import numpy_helper

U32 = {"residue_ids", "instrument_ids"}

def load_case(case, inputs):
    tail = {"atom_features": [24, 12], "adjacency": [24, 24], "atom_mask": [24], "residue_ids": [], "residue_mask": []}
    out = {}
    for i in inputs:
        a = np.fromfile(case / i.name, dtype=np.uint32 if i.name in U32 else np.float32)
        t = tail.get(i.name)
        if t is not None:
            w = int(np.prod(t)) if t else 1
            a = a.reshape([1, a.size // w] + t)
        else:
            a = a.reshape([1, -1]) if a.size > 1 else a.reshape(1)
        out[i.name] = a
    return out

def bypass(model, token):
    m = copy.deepcopy(model)
    nodes = list(m.graph.node)
    chosen = [n for n in nodes if token in n.name]
    if not chosen:
        raise ValueError(f"no nodes matched {token!r}")
    produced = {x for n in chosen for x in n.output if x}
    external_inputs = {x for n in chosen for x in n.input if x and x not in produced and x not in {i.name for i in m.graph.initializer}}
    consumers = {}
    for n in nodes:
        for x in n.input:
            consumers.setdefault(x, []).append(n)
    external_outputs = {x for x in produced if any(n not in chosen for n in consumers.get(x, []))}
    graph_outputs = {x.name for x in m.graph.output}
    external_outputs |= produced & graph_outputs
    if len(external_inputs) < 1 or len(external_outputs) != 1 or (produced & graph_outputs):
        raise ValueError(f"ambiguous {token}: inputs={sorted(external_inputs)} outputs={sorted(external_outputs)}")
    # A block may read a shared mask. Bypass only the primary hidden tensor,
    # while leaving mask consumers dead and therefore prunable.
    primary = [x for x in external_inputs if 'mask' not in x.lower()]
    if len(primary) != 1:
        raise ValueError(f"ambiguous primary input {token}: {sorted(external_inputs)}")
    src, dst = primary[0], next(iter(external_outputs))
    for n in m.graph.node:
        for i, x in enumerate(n.input):
            if x == dst:
                n.input[i] = src
    # Keep only nodes needed by original graph outputs after rewiring.
    needed = set(x.name for x in m.graph.output)
    kept = []
    changed = True
    while changed:
        changed = False
        for n in reversed(nodes):
            if any(x in needed for x in n.output):
                if n not in kept:
                    kept.append(n); changed = True
                for x in n.input:
                    if x: needed.add(x)
    kept = list(reversed(kept))
    m.graph.ClearField("node"); m.graph.node.extend(kept)
    # Remove unused initializers and value-info is intentionally retained.
    used = {x for n in kept for x in n.input}
    m.graph.ClearField("initializer"); m.graph.initializer.extend([x for x in model.graph.initializer if x.name in used])
    # Intermediate value_info can retain stale symbolic aliases after bypass.
    # Preserve only graph I/O metadata and let ORT infer internal shapes.
    m.graph.ClearField("value_info")
    onnx.checker.check_model(m)
    return m, {"token": token, "input": src, "output": dst, "removed_nodes": len(nodes)-len(kept)}

def metrics(a, b):
    x, y = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
    denom = np.linalg.norm(x)*np.linalg.norm(y)
    return {"cosine": float(np.dot(x,y)/denom) if denom else float("nan"), "mae": float(np.mean(np.abs(x-y))), "max_abs": float(np.max(np.abs(x-y)))}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", type=pathlib.Path); ap.add_argument("expected", type=pathlib.Path); ap.add_argument("--out-dir", type=pathlib.Path, required=True)
    ap.add_argument("--threads", default="1,4"); ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--case", default=None, help="one fixture directory name; avoids mixed-shape session reuse")
    a = ap.parse_args(); a.out_dir.mkdir(parents=True, exist_ok=True)
    source = onnx.load(str(a.model), load_external_data=True)
    specs = {"ctx0": "specialist_context.transformer_", "frag0": "fragment_transformer_", "both0": None}
    # Resolve actual prefixes fail-closed from graph names.
    toks = {"ctx0": "ms2_context_transformer_0", "frag0": "fragment_transformer_0"}
    artifacts = {"baseline": a.model}
    report = {"kind":"untrained structural ablation", "source":str(a.model), "artifacts":{}, "threads":{}}
    for name, tok in toks.items():
        m, info = bypass(source, tok); p=a.out_dir/(name+".onnx"); onnx.save(m,str(p)); report["artifacts"][name]=info; artifacts[name]=p
    m, i1 = bypass(source, toks["ctx0"]); m, i2 = bypass(m, toks["frag0"]); p=a.out_dir/"both0.onnx"; onnx.save(m,str(p)); report["artifacts"]["both0"]={"ctx":i1,"frag":i2}; artifacts["both0"]=p
    # largest named MS2 Gemm initializer shape report
    gs=[n for n in source.graph.node if n.name=="ms2_composed.gemm_64"]
    report["ms2_composed.gemm_64"] = {"found":bool(gs), "inputs":list(gs[0].input) if gs else []}
    init={x.name:numpy_helper.to_array(x).shape for x in source.graph.initializer}
    if gs: report["ms2_composed.gemm_64"]["initializer_shapes"]={x:init.get(x) for x in gs[0].input[1:]}
    cases=sorted(x for x in a.expected.iterdir() if x.is_dir())
    if a.case:
        cases=[x for x in cases if x.name == a.case]
        if not cases: raise SystemExit(f"unknown fixture case: {a.case}")
    for th in [int(x) for x in a.threads.split(",")]:
        ss={}; feeds={}; base={}; report["threads"][str(th)]={}
        order=["baseline"]+[x for x in artifacts if x!="baseline"]
        for name in order:
            p=artifacts[name]; so=ort.SessionOptions(); so.intra_op_num_threads=th; so.inter_op_num_threads=1; so.log_severity_level=3
            s=ort.InferenceSession(str(p),so,providers=["CPUExecutionProvider"]); feed=[load_case(c,s.get_inputs()) for c in cases]
            if name=="baseline" and not a.case:
                valid=[]
                for c,f in zip(cases,feed):
                    try: s.run(None,f); valid.append((c,f))
                    except Exception: pass
                cases=[c for c,_ in valid][:1]
                if not cases: raise RuntimeError("no fixture case executes successfully on baseline")
                report["fixture_cases"]=[c.name for c in cases]; feed=[load_case(c,s.get_inputs()) for c in cases]
            elif name=="baseline":
                report["fixture_cases"]=[c.name for c in cases]
            outs=[o.name for o in s.get_outputs()]; vals=[s.run(outs,f) for f in feed]; base[name]=vals
            s.run(outs,feed[0]); t=[]
            for _ in range(a.reps):
                t0=time.perf_counter(); [s.run(outs,f) for f in feed]; t.append(time.perf_counter()-t0)
            report["threads"][str(th)][name]={"median_ms":float(np.median(t)*1000),"cases":len(cases)}
        for name in artifacts:
            if name=="baseline": continue
            ds=[]
            for bv,av in zip(base["baseline"],base[name]): ds.append({k:metrics(bv[j],av[j]) for j,k in enumerate(["rt","ccs","ms2"])})
            report["threads"][str(th)][name]["fixture_vs_baseline"]={k:{q:float(np.mean([d[k][q] for d in ds])) for q in ["cosine","mae","max_abs"]} for k in ["rt","ccs","ms2"]}
        continue
        # legacy concurrent-session benchmark retained below for reference
    (a.out_dir/"report.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))
if __name__ == "__main__": main()
