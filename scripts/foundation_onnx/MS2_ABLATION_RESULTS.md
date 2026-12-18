# MS2 structural ablation experiment

Date: 2026-12-18. This is an **untrained structural ablation**, not a trained reduced model.

Harness: `scripts/foundation_onnx/ms2_ablation.py`

It loads the source ONNX read-only, bypasses the complete `ms2_context_transformer_0` and `fragment_transformer_0` blocks, prunes nodes no longer reachable from the original graph outputs, and preserves all original graph input/output names. It fails closed when a block does not have one unambiguous primary hidden input and one externally consumed output. It emits `ctx0.onnx`, `frag0.onnx`, `both0.onnx`, and `report.json` under the requested output directory.

## Local run

Source: `/home/singjc/.jcode/scratch/slim_release/redeem-foundation-v0.1.3-distill-l2p32s-onnx/model.onnx`

Fixtures: source `expected/` directory. ORT 1.32.0, ONNX 1.23.2, CPU.

The harness successfully emitted all three reduced artifacts and ONNX checker accepted them. The timing run was blocked by the source model's fixed-shape metadata when the fixture cohort contains both 63- and 64-residue cases. ORT reports a buffer shape mismatch in the existing CCS transformer (`{1,63,320} != {1,64,320}`), including on the baseline session. Therefore no runtime or fidelity number is claimed. This is a fixture/runtime compatibility limitation, not evidence that the bypass is bit-identical or that it speeds up inference.

The corrected run completed on the compatible `canonical_residue_mods` fixture using separate sequential ORT sessions per artifact. Warmed repeated median wall-clock, excluding session load:

| threads | baseline | ctx0 | frag0 | both0 |
|---:|---:|---:|---:|---:|
| 1 | 12.736 ms | 11.599 ms | 11.505 ms | 10.367 ms |
| 4 | 5.923 ms | 5.757 ms | 5.883 ms | 6.588 ms |

These are fixture-only measurements, not full-cohort claims. Relative to baseline, RT and CCS were exactly unchanged on this fixture. MS2 flattened fidelity was:

- `ctx0`: cosine 0.882388, MAE 0.002805, max absolute error 0.393090
- `frag0`: cosine 0.730056, MAE 0.004614, max absolute error 0.419848
- `both0`: cosine 0.433395, MAE 0.006178, max absolute error 0.658339

The source node named `ms2_composed.gemm_64` was not present. The largest matching MS2 hidden projection is represented by inputs `ms2_composed.base_features_flat`, `heads.ms2.hidden.weight`, and `heads.ms2.hidden.bias`, with initializer shapes `[640, 960]` and `[640]`.

The mixed-shape full fixture cohort must still be measured by separate compatible-shape sessions. The prior shape failure was caused by stale intermediate `value_info`, now cleared by the harness.
