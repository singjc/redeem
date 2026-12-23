#!/usr/bin/env python3
"""Self-contained ONNX bypass tests, no private model checkpoint required."""
import pathlib
import sys
import unittest

import onnx
from onnx import helper, TensorProto

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import ms2_ablation


class AblationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        value = lambda name, shape: helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)
        nodes = [
            helper.make_node("Identity", ["hidden"], ["rt"], name="rt"),
            helper.make_node("Identity", ["hidden"], ["ccs"], name="ccs"),
            helper.make_node("Mul", ["hidden", "mask"], ["context_masked"],
                             name="ms2_context_transformer_0.mask"),
            helper.make_node("Add", ["context_masked", "bias"], ["context_out"],
                             name="ms2_context_transformer_0.add"),
            helper.make_node("Mul", ["context_out", "mask"], ["fragment_masked"],
                             name="fragment_transformer_0.mask"),
            helper.make_node("Add", ["fragment_masked", "bias"], ["fragment_out"],
                             name="fragment_transformer_0.add"),
            helper.make_node("Relu", ["fragment_out"], ["ms2"], name="ms2_output"),
        ]
        shape = ["batch", "sequence", 2]
        graph = helper.make_graph(
            nodes, "synthetic_joint_model",
            [value("hidden", shape), value("mask", ["batch", "sequence", 1])],
            [value(name, shape) for name in ["rt", "ccs", "ms2"]],
            [helper.make_tensor("bias", TensorProto.FLOAT, [2], [0.1, 0.2])],
            value_info=[value("context_out", ["batch", "stale_token_alias", 2])],
        )
        cls.model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
        cls.io = ([x.SerializeToString() for x in cls.model.graph.input],
                  [x.SerializeToString() for x in cls.model.graph.output])

    def test_bypasses_preserve_io_and_validate(self):
        original = self.model.SerializeToString()
        for token in ("ms2_context_transformer_0", "fragment_transformer_0"):
            reduced, info = ms2_ablation.bypass(self.model, token)
            onnx.checker.check_model(reduced)
            self.assertEqual(self.io, ([x.SerializeToString() for x in reduced.graph.input],
                                       [x.SerializeToString() for x in reduced.graph.output]))
            self.assertEqual(len(reduced.graph.value_info), 0)
            self.assertGreater(info["removed_nodes"], 0)
        self.assertEqual(original, self.model.SerializeToString())

    def test_missing_token_fails_closed(self):
        with self.assertRaises(ValueError):
            ms2_ablation.bypass(self.model, "does_not_exist")

    def test_ambiguous_hidden_inputs_fail_closed(self):
        model = onnx.ModelProto()
        model.CopyFrom(self.model)
        block = next(node for node in model.graph.node
                     if node.name == "ms2_context_transformer_0.add")
        block.input[1] = "another_hidden"
        with self.assertRaisesRegex(ValueError, "ambiguous primary"):
            ms2_ablation.bypass(model, "ms2_context_transformer_0")


if __name__ == "__main__":
    unittest.main()
