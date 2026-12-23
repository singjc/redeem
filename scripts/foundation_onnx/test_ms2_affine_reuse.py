#!/usr/bin/env python3
"""Portable numeric and fail-closed tests for the actual affine rewrite."""
import unittest

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper

from ms2_affine_reuse import transform


def toy(batch=1, cleavages=1):
    value = lambda name, shape: helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, shape)
    inputs = [value("left", [batch, cleavages, 320]),
              value("right", [batch, cleavages, 320]), value("task", [batch, 1, 320])]
    rng = np.random.default_rng(17)
    weights = rng.normal(0, 0.03, (640, 960)).astype(np.float32)
    bias = rng.normal(0, 0.01, 640).astype(np.float32)
    initializers = [numpy_helper.from_array(weights, "heads.ms2.hidden.weight"),
                    numpy_helper.from_array(bias, "heads.ms2.hidden.bias"),
                    numpy_helper.from_array(np.array([batch, cleavages, 320], np.int64), "expand_shape"),
                    numpy_helper.from_array(np.array([-1, 960], np.int64), "flat_shape")]
    nodes = [helper.make_node("Identity", ["task"], ["task_u"], name="task_identity"),
             helper.make_node("Expand", ["task_u", "expand_shape"], ["task_e"], name="task_expand"),
             helper.make_node("Concat", ["left", "right", "task_e"], ["features"], name="ms2_composed.concat", axis=2),
             helper.make_node("Reshape", ["features", "flat_shape"], ["flat"], name="ms2_composed.reshape"),
             helper.make_node("Gemm", ["flat", "heads.ms2.hidden.weight", "heads.ms2.hidden.bias"], ["y"],
                              name="ms2_composed.gemm_64", transB=1)]
    graph = helper.make_graph(nodes, "toy", inputs, [value("y", [None, 640])], initializers)
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])


class AffineReuseTests(unittest.TestCase):
    def test_numeric_varied_shapes(self):
        rng = np.random.default_rng(3)
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        for batch, cleavages in [(1, 1), (2, 3), (3, 5)]:
            with self.subTest(batch=batch, cleavages=cleavages):
                source = toy(batch, cleavages)
                original = source.SerializeToString()
                optimized, _ = transform(source)
                self.assertEqual(original, source.SerializeToString())
                feed = {"left": rng.normal(size=(batch, cleavages, 320)).astype(np.float32),
                        "right": rng.normal(size=(batch, cleavages, 320)).astype(np.float32),
                        "task": rng.normal(size=(batch, 1, 320)).astype(np.float32)}
                baseline = ort.InferenceSession(original, options, providers=["CPUExecutionProvider"]).run(None, feed)[0]
                actual = ort.InferenceSession(optimized.SerializeToString(), options,
                                             providers=["CPUExecutionProvider"]).run(None, feed)[0]
                np.testing.assert_allclose(baseline, actual, rtol=2e-5, atol=2e-5)

    def test_malformed_fail_closed(self):
        source = toy()
        source.graph.node[-1].attribute[0].i = 0
        with self.assertRaises(ValueError):
            transform(source)

    def test_preserves_io_and_prunes_stale_or_dead_nodes(self):
        source = toy()
        source.graph.value_info.append(helper.make_tensor_value_info("stale", onnx.TensorProto.FLOAT, [1]))
        optimized, info = transform(source)
        for field in ("input", "output"):
            self.assertEqual([x.SerializeToString() for x in getattr(source.graph, field)],
                             [x.SerializeToString() for x in getattr(optimized.graph, field)])
        self.assertFalse(optimized.graph.value_info)
        self.assertEqual(info["variant"], "base_only")
        self.assertFalse(any(node.name == "task_expand" for node in optimized.graph.node))

    def test_rejects_gemm_scaling_or_transpose(self):
        for attribute, value in [("alpha", 0.5), ("beta", 0.0), ("transA", 1)]:
            with self.subTest(attribute=attribute):
                source = toy()
                source.graph.node[-1].attribute.append(helper.make_attribute(attribute, value))
                with self.assertRaisesRegex(ValueError, "unsupported transpose or scaling"):
                    transform(source)

    def test_rejects_task_that_varies_by_cleavage(self):
        source = toy(1, 2)
        source.graph.input[-1].type.tensor_type.shape.dim[1].dim_value = 2
        with self.assertRaises((ValueError, onnx.shape_inference.InferenceError)):
            transform(source)

    def test_preserves_another_consumer_of_original_concat(self):
        source = toy()
        source.graph.output.append(helper.make_tensor_value_info("features", onnx.TensorProto.FLOAT, [None, None, 960]))
        optimized, _ = transform(source)
        self.assertTrue(any(n.name == "ms2_composed.concat" for n in optimized.graph.node))
        self.assertFalse(any(n.name == "ms2_composed.reshape" for n in optimized.graph.node))
        onnx.checker.check_model(optimized)


if __name__ == "__main__":
    unittest.main()
