#!/usr/bin/env python3
import copy
import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper
from ms2_affine_reuse import transform

def toy():
    ins=[helper.make_tensor_value_info("left",onnx.TensorProto.FLOAT,[None,None,320]),helper.make_tensor_value_info("right",onnx.TensorProto.FLOAT,[None,None,320]),helper.make_tensor_value_info("task",onnx.TensorProto.FLOAT,[None,1,320])]
    out=helper.make_tensor_value_info("y",onnx.TensorProto.FLOAT,[None,640])
    w=np.arange(640*960,dtype=np.float32).reshape(640,960)/1000
    b=np.arange(640,dtype=np.float32)/100
    init=[numpy_helper.from_array(w,"heads.ms2.hidden.weight"),numpy_helper.from_array(b,"heads.ms2.hidden.bias"),numpy_helper.from_array(np.array([1,1,320],np.int64),"expand_shape"),numpy_helper.from_array(np.array([-1,960],np.int64),"flat_shape")]
    ns=[helper.make_node("Identity",["task"],["task_u"],name="task_identity"),helper.make_node("Expand",["task_u","expand_shape"],["task_e"],name="task_expand"),helper.make_node("Concat",["left","right","task_e"],["features"],name="ms2_composed.concat",axis=2),helper.make_node("Reshape",["features","flat_shape"],["flat"],name="ms2_composed.reshape"),helper.make_node("Gemm",["flat","heads.ms2.hidden.weight","heads.ms2.hidden.bias"],["y"],name="ms2_composed.gemm_64",transB=1)]
    g=helper.make_graph(ns,"toy",ins,[out],init); return helper.make_model(g,opset_imports=[helper.make_opsetid("",13)])

def test_numeric_varied_shapes():
    rng=np.random.default_rng(3)
    for b,c in [(1,1),(2,3),(3,5)]:
        src=toy(); opt,_=transform(src)
        left=rng.normal(size=(b,c,320)).astype(np.float32); right=rng.normal(size=(b,c,320)).astype(np.float32); task=rng.normal(size=(b,1,320)).astype(np.float32)
        # Toy Expand shape is irrelevant to transform graph execution, replace with proper shape.
        for m in (src,opt):
            for n in m.graph.node:
                if n.name=="task_expand": n.input[1]="shape_runtime"
            found=[x for x in m.graph.initializer if x.name=="shape_runtime"]
            if not found: m.graph.initializer.append(numpy_helper.from_array(np.array([b,c,320],np.int64),"shape_runtime"))
        feed={"left":left,"right":right,"task":task}
        a=ort.InferenceSession(src.SerializeToString(),providers=["CPUExecutionProvider"]).run(None,feed)[0]
        z=ort.InferenceSession(opt.SerializeToString(),providers=["CPUExecutionProvider"]).run(None,feed)[0]
        np.testing.assert_allclose(a,z,rtol=2e-5,atol=2e-5)

def test_malformed_fail_closed():
    bad=toy(); bad.graph.node[-1].attribute[0].i=0
    try: transform(bad)
    except ValueError: pass
    else: raise AssertionError("malformed Gemm was accepted")

def test_preserves_io_names_and_clears_value_info():
    src=toy(); src.graph.value_info.append(helper.make_tensor_value_info("stale",onnx.TensorProto.FLOAT,[1]))
    opt,info=transform(src)
    assert [x.name for x in opt.graph.input]==[x.name for x in src.graph.input]
    assert [x.name for x in opt.graph.output]==[x.name for x in src.graph.output]
    assert not opt.graph.value_info and info["variant"]=="base_only"
