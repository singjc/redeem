#!/usr/bin/env python3
import pathlib, sys, unittest
import onnx
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import ms2_ablation

MODEL = pathlib.Path('/home/singjc/.jcode/scratch/slim_release/redeem-foundation-v0.1.3-distill-l2p32s-onnx/model.onnx')

class AblationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = onnx.load(str(MODEL), load_external_data=True)
        cls.io = ([x.name for x in cls.model.graph.input], [x.name for x in cls.model.graph.output])

    def test_bypasses_preserve_io_and_validate(self):
        for token in ('ms2_context_transformer_0', 'fragment_transformer_0'):
            reduced, info = ms2_ablation.bypass(self.model, token)
            onnx.checker.check_model(reduced)
            self.assertEqual(self.io, ([x.name for x in reduced.graph.input], [x.name for x in reduced.graph.output]))
            self.assertEqual(len(reduced.graph.value_info), 0)
            self.assertGreater(info['removed_nodes'], 0)

    def test_ambiguous_token_fails_closed(self):
        with self.assertRaises(ValueError):
            ms2_ablation.bypass(self.model, 'does_not_exist')

if __name__ == '__main__': unittest.main()
