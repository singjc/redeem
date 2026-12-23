# MS2 structural ablation experiment

Date: 2026-12-18. These are **untrained structural ablations**, not accuracy-preserving optimized models.

## Scope and implementation

`scripts/foundation_onnx/ms2_ablation.py` reads the source ONNX without modifying it, bypasses a complete context transformer (`ctx0`), fragment transformer (`frag0`), or both (`both0`), then prunes unreachable work. All original graph inputs and the joint `rt`, `ccs`, `ms2` outputs remain. The native inverse architecture is untouched. Bypass discovery fails closed on ambiguous primary inputs or externally consumed outputs. Intermediate `value_info` is removed to prevent stale symbolic dimensions from breaking ORT buffer planning. Missing fixtures and inference failures are errors, not silently excluded cases.

Source: `redeem-foundation-v0.1.3-distill-l2p32s-onnx/model.onnx`, ONNX 1.23.2, ORT 1.32.0 CPU, `ORT_ENABLE_ALL`. This checkpoint has two shared trunk layers, pair dimension 32, model width 320, one context transformer and one fragment transformer.

## Actual precursor cohort

The Andes integration runner consumed **11,647 precursor records**, batch size 32 with length buckets, one worker and one intra-op thread. RT, CCS and MS2 were requested together in each forward call. The input TSV also has a completion footer, which is not a precursor. The runner exports the first four MS2 channels, so the following cohort metrics are explicitly limited to those channels.

| Model | Mean MS2 cosine vs original | 5th percentile cosine | Mean cosine vs observed labels, n=4,552 | Max RT / CCS change |
|---|---:|---:|---:|---:|
| Original | 1.000000 | 1.000000 | 0.897674 | 0 / 0 |
| ctx0 | 0.641374 | 0.442504 | 0.657685 | 0 / 0 |
| frag0 | 0.655079 | 0.408493 | 0.585834 | 0 / 0 |
| both0 | 0.438362 | 0.179167 | 0.416185 | 0 / 0 |

These observed-label scores are not the teacher-vector agreement metric reported in earlier student comparisons. Both comparisons above reject every untrained layer-removal candidate. Retraining or distillation is required before any accuracy claim.

### Wall-clock timings, seconds for the complete cohort

| Run / order | Original | ctx0 | frag0 | both0 |
|---|---:|---:|---:|---:|
| Initial baseline, before metadata correction | 26.174 | failed | not run | not run |
| Corrected, ctx0 then frag0 then both0 | not run | 23.355 | 24.461 | 28.766 |
| Repeat, both0 then frag0 then ctx0 then original | 38.727 | 35.349 | 39.759 | 25.040 |

Host/runtime drift is substantial. The first baseline and corrected variants were separate invocations. **Do not infer a reliable speedup from these comparisons**, or convert percentages of profiled node time into guaranteed end-to-end gains. In particular, neither a 20% overall gain nor a deployable faster checkpoint has been established.

Artifacts and raw predictions: `/home/singjc/.jcode/scratch/cmp/ms2_head_cohort_20261218/`. `fidelity.json` contains row-aligned calculations. Input: `/home/singjc/.jcode/scratch/cmp/post_56894730_meta.tsv`. Label reference: `/home/singjc/.jcode/scratch/cmp/targets.tsv`. The integration test binary is `andes-foundation-dynlen/target/release/deps/cohort_compare-7fda0466345e4370`, test `cohort_predict_and_time`, `COHORT_SINGLE=1 COHORT_BATCH=32`.

## Single-fixture timing, not a cohort estimate

On `expected/canonical_residue_mods`, sequential artifact sessions produced these warmed medians:

| Threads | Original | ctx0 | frag0 | both0 |
|---:|---:|---:|---:|---:|
| 1 | 12.736 ms | 11.599 ms | 11.505 ms | 10.367 ms |
| 4 | 5.923 ms | 5.757 ms | 5.883 ms | 6.588 ms |

MS2 flattened cosines on this one fixture were 0.882388, 0.730056, and 0.433395. RT and CCS were unchanged. This fixture is not representative of the complete cohort's fidelity loss. The earlier mixed-shape error was resolved by removing stale intermediate shape annotations, not by discarding failing records.

## Projection identity and next experiment

`ms2_composed.gemm_64` **is present**. It is the base head's `Gemm(base_features_flat, heads.ms2.hidden.weight, heads.ms2.hidden.bias)`, with weight shape `[640, 960]`, bias `[640]`, `transB=1`. It is not a transformer layer. Its features concatenate left residue, right residue and the repeated task embedding. Profiled cost was approximately 6.4% of forward node time. Reusing the task projection could remove approximately one third of this projection's multiplication work, not one third of the complete model. See `MS2_AFFINE_REUSE_RESULTS.md` for the algebraic experiment.

## Training validation

The native test `ms2_layer_ablations_support_joint_forward_and_backward` passes all three variants through joint forward and MS2 backpropagation, including nonnegative finite MS2, masked padding, unchanged RT/CCS, and nonzero fragment-projection gradients. This validates implementation plumbing, not trained accuracy.

The bounded smoke preparer reads at most 4,097 transition rows, retains 4,093 complete rows / 684 precursor keys from the actual source, builds a manifest from loaded records, and caps each arm at two curriculum cycles (ten stage updates) and one validation batch. The protected holdout is never selected. Missing holdout accession entries are cleared only in the generated smoke configuration. Measured-mobility consensus is disabled only in this MS2-only smoke because no eligible mobility labels exist. The curriculum, inverse stage and full production holdout guards remain intact.

Codon CPU builds 59108808 and 59111150 passed. GPU smoke 59109731 stopped immediately on absent holdout-source validation. After the smoke-only correction, 59110117 reached the actual small corpus but stopped on checkpoint target-normalization mismatch. Neither failed job performed training. The opt-in `normalization_checkpoint` freezes validated checkpoint target statistics for fine-tuning, while default runs still fit TRAIN only and checkpoint compatibility checks remain unchanged. GPU retry 59111194 then loaded all 321 warm-start tensors with zero missing tensors or shape mismatches, but stopped on missing measured-mobility consensus targets. That stage's optional consensus fit is now disabled only in the generated MS2-only smoke.

**Final real GPU smoke 59111653 passed all four arms in 26 seconds**, from 2026-12-18 22:56:15 to 22:56:39 UTC (scheduler elapsed 26 seconds including startup). Each arm performed two five-stage curriculum cycles, validated, and published `epoch_001/model.safetensors` plus `metadata.yaml`. Checkpoint metadata confirms the intended specialist layer counts, the same inverse architecture in every arm, and target normalization exactly equal to the reference student checkpoint.

| Arm | Context / fragment layers | Arm elapsed, rounded seconds | Published weights, bytes |
|---|---:|---:|---:|
| baseline | 1 / 1 | 7 | 52,735,352 |
| ctx0 | 0 / 1 | 5 | 49,446,584 |
| frag0 | 1 / 0 | 6 | 49,446,576 |
| both0 | 0 / 0 | 6 | 46,157,808 |

These times are **GPU pipeline-smoke durations, not inference benchmarks**. Validation had only eight MS2 spectra and no measured RT/CCS labels, so its scores cannot establish generalization or choose a production architecture. Inverse evaluation was disabled for bounded runtime, and equal inverse architecture is not an inverse-accuracy claim. None of the two-cycle checkpoints is promoted. No full retraining campaign has been started. Raw verification: `/home/singjc/.jcode/scratch/cmp/ms2_head_cohort_20261218/training_smoke_result.json`. Remote run: `distill_v013/ms2_head_smoke_20261218_r4/`.

Follow-on evidence is in `MS2_HEAD_PILOT_RESULTS.md`: the trained ctx0 smoke exports one operational joint model after intermediate-shape metadata cleanup, but its actual 11,647-row cohort scores fail all three property gates. The larger bounded recovery pilot stopped before GPU submission because 19.44% of precursor keys lacked historical-manifest coverage, exceeding its 5% guard. No recovered or deployable architecture is claimed.

## Regression checks

- `cargo test -p redeem-properties --lib --no-default-features foundation::training::tests::`: **35 passed**, including six normalization-checkpoint tests, all three small-corpus manifest tests, historical defaults, teacher-frozen distillation, and forward/inverse loss checks.
- `test_ms2_affine_reuse.py`: **6 passed**, synthetic numeric parity and fail-closed graph contracts.
- `test_ms2_ablation.py`: **3 passed**, portable structural bypass checks without private checkpoints.
- `test_ms2_head_smoke.py`: **3 passed**, actual bounded generator, no overwrite, protected-source rejection, frozen normalization and missing-mobility adaptation.
- `bash -n scripts/foundation_distill/ms2_head_smoke.sbatch`: passed.

The normalization-fix binary SHA-256 is `ec142b87a55e253317df9e13ed384c540a0241eee28ebc254c9b4929cbcd3145`, built from the isolated `d29dc59` source with `training.rs` from `45b27a5`. Reproduce using `prepare_ms2_head_smoke.py` followed by `PREBUILT=... MS2_SMOKE_RUN=... sbatch scripts/foundation_distill/ms2_head_smoke.sbatch`. Each arm has a strict 100-second timeout and must publish both weights and checkpoint metadata to pass.
