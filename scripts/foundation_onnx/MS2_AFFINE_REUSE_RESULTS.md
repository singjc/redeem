# MS2 affine task-projection reuse

Date: 2026-12-18. **Prediction-preserving prototype, not promoted as a generally faster model.** No retraining, quantization, width reduction or layer removal is used. One ONNX forward still predicts RT, CCS and MS2 together. Native inverse-spectrum support is unchanged.

## Algebra and guarded graph rewrite

Target `ms2_composed.gemm_64` uses `[640,960]` weights and a `[640]` bias. Its 960 features concatenate left residue, right residue and a task embedding of width 320 each. For each peptide, the task embedding is identical at every cleavage:

```text
[left, right, task] @ W.T + b
= [left, right] @ W_lr.T + task_unexpanded @ W_task.T + b
```

`scripts/foundation_onnx/ms2_affine_reuse.py` moves the task multiplication before its cleavage-axis broadcast. It writes a separate artifact, preserves all original graph inputs and outputs, clears stale intermediate shape annotations, and prunes unreachable work. The final graph has 773 nodes versus 784 original nodes.

Guards require the exact projection weight/bias names and float32 shapes, unscaled `Gemm` with `transA=0, transB=1`, complete feature-row flattening, a three-way axis-2 concat, an Expand-produced task path, proven rank-3 feature widths of 320, and a singleton unexpanded task cleavage axis. An independently consumed original concat is preserved. Six portable unittest cases cover varied batch/cleavage shapes, numeric agreement, source immutability, original I/O metadata, pruning, malformed Gemm, scaling/transpose rejection, task singleton validation and shared consumers.

The projection accounted for approximately 6.4% of earlier profiled forward node time. This rewrite removes roughly one third of that projection's multiplications at long sequence lengths, not one third of the entire model. Extra operators and lost kernel fusion can outweigh the saved arithmetic.

## Numeric results

Source: `slim_release/redeem-foundation-v0.1.3-distill-l2p32s-onnx/model.onnx`. Final artifact: `/home/singjc/.jcode/scratch/cmp/ms2_head_cohort_20261218/models/affine_hardened/model.onnx`.

- Actual Andes integration workflow: **11,647 precursor rows**, batch 32 with length buckets, all three properties requested jointly, one worker and one intra-op thread. Row-aligned first-four-channel MS2 comparison: mean cosine **0.999999999999929**, fifth-percentile **0.999999999999673**, maximum difference **0.000001** in rounded prediction TSVs. RT and CCS differences are exactly zero.
- All four real binary-tensor fixtures were also evaluated with separate per-shape sessions. Across complete MS2 output tensors, maximum absolute differences were **1.19e-7 to 2.38e-7**. RT and CCS were exactly unchanged. Floating-point reassociation means this is not bit-identical MS2.

## Runtime results and limits

ORT 1.32.0 CPU, `ORT_ENABLE_ALL`, inter-op threads 1. `benchmark_ms2_pair.py` provides alternating baseline/candidate execution after three warmups, with all three outputs requested together. The paired statistic is the median of per-pair candidate/baseline ratios, not the ratio of the separate medians.

| Fixture | Intra-op threads | Repetitions | Baseline median ms | Candidate median ms | Median paired candidate / baseline |
|---|---:|---:|---:|---:|---:|
| canonical_residue_mods | 1 | 21 | 12.693 | 12.536 | 0.9815 |
| open_mass_and_unknown_context | 1 | 21 | 12.976 | 12.786 | 0.9778 |
| terminal_acetylation | 1 | 21 | 12.850 | 12.629 | 0.9896 |
| unmodified_peptide | 1 | 21 | 12.885 | 12.913 | 0.9728 |
| canonical_residue_mods | 4 | 21 | 11.696 | 13.525 | **1.1953** |

An earlier 41-pair one-thread canonical run gave a paired ratio 0.9797, but higher absolute medians (27.127 / 25.863 ms), illustrating host drift. The worker's earlier sequential 11-repetition fixture run was 12.655 / 13.303 ms, a 5.1% regression.

Actual full-cohort runs, seconds:

| Invocation / order | Baseline | Candidate | Qualification |
|---|---:|---:|---|
| Baseline then initial candidate | 26.76 | 52.42 | Initial pre-pruning prototype, strong drift |
| Final pruned candidate then baseline | 44.40 | 42.93 | Approximately 3.3% lower candidate time in this run only |

The final candidate is promising only as a **small single-thread optimization**. These measurements do not establish a repeatable full-cohort gain, and the four-thread fixture regression rejects unconditional deployment. No production checkpoint, export default or inference model has been changed. Larger MS2 gains still require trained architectural reduction rather than this arithmetic rearrangement.

Raw reports: `/home/singjc/.jcode/scratch/cmp/ms2_head_cohort_20261218/{affine_paired_fixture.json,affine_multi_fixture.json,affine_hardened_reverse/fidelity.json,affine_hardened_reverse/timing.tsv}`. The initial worker artifact was moved out of the source tree to `worker_affine_first_artifact/` under the same experiment directory.

Reproduce a paired fixture run:

```bash
python scripts/foundation_onnx/ms2_affine_reuse.py SOURCE/model.onnx --out-dir NEW_ARTIFACT_DIR
python scripts/foundation_onnx/benchmark_ms2_pair.py SOURCE/model.onnx \
  NEW_ARTIFACT_DIR/ms2_affine_reuse_base_only.onnx \
  SOURCE/expected/canonical_residue_mods --threads 1 --reps 41 --output NEW_REPORT.json
```

Output directories and reports must be new. Neither command overwrites the source ONNX.
