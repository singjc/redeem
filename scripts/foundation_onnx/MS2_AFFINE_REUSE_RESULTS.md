# MS2 affine reuse

- Variant: `base_only`, source mode projection.
- Target: `ms2_composed.gemm_64`, weight `[640, 960]`, bias `[640]`.
- Decomposition: `[left,right] @ W_lr.T + task_unexpanded @ W_task.T + bias`, then reshape to `[-1,640]` under the original Gemm output name.
- Fail-closed checks cover target Gemm attributes, three-way axis-2 Concat, Expand-produced task path, and initializer shapes.
- Canonical artifact: `.ms2_affine_artifact/ms2_affine_reuse_base_only.onnx`.
- Toy parity: passed for `(B,C)=(1,1),(2,3),(3,5)` plus malformed-graph rejection and I/O/value-info checks.
- Real fixture parity and timing: `/home/singjc/.jcode/scratch/expected-teacher/canonical_residue_mods`, all outputs `rt/ccs/ms2` matched. Original median `12.6549 ms`; optimized median `13.3032 ms` using ORT_ENABLE_ALL, intra/inter threads 1, warm 3, reps 11. This single fixture was 5.1% slower after decomposition.
- Source projection estimate: 6.4% of forward, with an algebraic 1/3 MAC reduction in that projection only. Full-cohort timing remains for the root session.
