# MS2 structural ablation experiment

Date: 2026-12-18. This is an **untrained structural ablation**, not a trained reduced model.

Harness: `scripts/foundation_onnx/ms2_ablation.py`

It loads the source ONNX read-only, bypasses the complete `ms2_context_transformer_0` and `fragment_transformer_0` blocks, prunes nodes no longer reachable from the original graph outputs, and preserves all original graph input/output names. It fails closed when a block does not have one unambiguous primary hidden input and one externally consumed output. It emits `ctx0.onnx`, `frag0.onnx`, `both0.onnx`, and `report.json` under the requested output directory.

## Local run

Source: `/home/singjc/.jcode/scratch/slim_release/redeem-foundation-v0.1.3-distill-l2p32s-onnx/model.onnx`

Fixtures: source `expected/` directory. ORT 1.32.0, ONNX 1.23.2, CPU.

The harness successfully emitted all three reduced artifacts and ONNX checker accepted them. The timing run was blocked by the source model's fixed-shape metadata when the fixture cohort contains both 63- and 64-residue cases. ORT reports a buffer shape mismatch in the existing CCS transformer (`{1,63,320} != {1,64,320}`), including on the baseline session. Therefore no runtime or fidelity number is claimed. This is a fixture/runtime compatibility limitation, not evidence that the bypass is bit-identical or that it speeds up inference.

The four fixture directories discovered were `canonical_residue_mods`, `open_mass_and_unknown_context`, `terminal_acetylation`, and `unmodified_peptide`; each can execute in isolation in a fresh ORT session, but the mixed-shape warmed cohort cannot be reused by this fixed-shape model session.

`ms2_composed.gemm_64` is included in the harness report when present, with its initializer names and shapes. No full-cohort fidelity result is available. Any future timing must use separate sessions per compatible shape or a correctly dynamic exported model, and must report fixture-only versus full-cohort results separately.
