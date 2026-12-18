# Bounded MS2-head recovery pilot status

Date: 2026-12-18. Branch: `feature/foundation-ms2-head`, based on `origin/develop`. No deployed model, default export, or inverse-spectrum architecture was changed by these experiments.

## Decision

**No production-worthy MS2-head speedup has been established.** The four-arm, two-cycle training smoke succeeded, but it is not a recovery or generalization result. A larger, strictly capped baseline/ctx0 pilot was prepared and then correctly stopped by its historical-manifest coverage guard **before any new GPU job was scheduled**. Do not silently resplit the source, train unknown historical sequences, weaken the guard, or start a full training campaign.

The MS2 head accounts for approximately 31% of the profiled forward node time. Its context and fragment transformers account for approximately 10.3% and 9.7% of the whole forward respectively. Removing the context transformer is a plausible recovery experiment, not a guaranteed wall-clock gain. The shared encoder is a larger aggregate component, approximately 41%. See `MS2_ABLATION_RESULTS.md` and `MS2_AFFINE_REUSE_RESULTS.md` for the measured fidelity failures and noisy CPU timings.

## Bounded preparation and stop evidence

`prepare_ms2_head_pilot.py` uses a required historical sequence-partition manifest. It reads **at most 50,000 manifest entries**, and reads **at most 65,537 source transitions** to retain at most 65,536 rows while dropping an incomplete boundary precursor. Only explicitly historical-TRAIN sequences can survive. Known historical validation/test and unknown sequences are counted separately and excluded. It requires at least 256 retained precursor keys and rejects an unknown-key fraction greater than 5%.

Real source: `openswath_results_finetuning.tsv`. Historical manifest: `rt_import_full_49176766/prepared/benchmark_expanded_sequence_split.tsv` (11.8 GB, not read in full).

| Bounded source prefix | Retained complete rows | Precursor keys | Historical TRAIN keys | Historical validation/test excluded | Unknown excluded |
|---:|---:|---:|---:|---:|---:|
| 65,536 requested | 65,535 | 10,949 | 7,982 | 838 | 2,129 (19.44%) |
| 32,768 requested | bounded before filtering | 5,472 | 4,007 | 409 | 1,056 (19.30%) |
| 16,384 requested | bounded before filtering | 2,736 | 1,989 | 201 | 546 (19.96%) |
| 8,192 requested | bounded before filtering | 1,368 | 996 | 98 | 274 (20.03%) |

The 65,536-prefix retained 47,784 historical-TRAIN transitions before the coverage guard rejected preparation. The first 50,000 manifest entries contain 43,728 distinct sequences and extend to original record index 62,548. The manifest's early original indices already contain gaps. Thus neither a full-file scan nor a relaxed unknown threshold is justified by these diagnostics. The precise reason that these bounded source sequences are absent from the historical selection remains unresolved. **Unknown does not mean historical TRAIN.** No pilot directory was published and no pilot checkpoint exists.

The source-bounded experiment must not be described as representative of the full corpus. Even after historical coverage is resolved, its new internal validation split would use historical TRAIN sequences: unseen by this fine-tuning attempt, not unseen during pretraining.

## Implemented pilot limits, not a completed training result

The preparer emits only baseline (1 context / 1 fragment layer) and ctx0 (0 / 1). Both use the same source, new manifest-building contract, seed and initialization seed 20261218, reference target normalization, frozen teacher, one epoch, 64 curriculum cycles maximum (320 five-stage updates), property batch 16, inverse/representation batch 8, and at most 32 validation batches (up to 256 records). The inverse architecture and training objectives remain enabled. Expensive inverse/generation validation probes are disabled only for the bounded run. No inverse-accuracy claim follows.

`ms2_head_pilot.sbatch` allows only the two arms, has a strict 180-second timeout per arm and a seven-minute scheduler limit, refuses existing arm model directories, requires real checkpoint weights plus metadata, and appends successful completion markers to arm logs. It was syntax checked but **not submitted**.

`summarize_ms2_head_pilot.py` requires successful training markers, nonempty checkpoints, expected layer counts, finite validation cosines, at least 128 matching validation records, consistent target normalization, deterministic data/seeds/limits and matching inverse model/objectives. Its local recovery gate is a mean observed MS2 cosine drop no greater than 0.002 against the same-trained baseline. Matching counts and deterministic config are not independent proof of sample identity. Missing/inconsistent evidence fails closed, while an ordinary accuracy failure writes a failure report.

`score_ms2_pilot.py` scores a fixed precursor identity set without silently intersecting predictions. It rejects missing, duplicate, malformed or nonfinite outputs. Cohort outputs cover the first four MS2 channels. Its original-checkpoint gates are MS2 mean observed-cosine drop <= 0.002, raw harmonized-frame RT MAE increase <= 0.05, and CCS MAE increase <= 0.2. These are accuracy gates only. Repeatable CPU improvement and independent inverse evaluation are also required before promotion.

## Trained zero-context export preflight

A genuinely trained ctx0 checkpoint from the successful two-cycle smoke (`ms2_head_smoke_20261218_r4/ctx0/model/epoch_001`) was downloaded and exported with the native `foundation_export_onnx` example. The export is a **single joint RT/CCS/MS2 ONNX graph**, 25.2 MB. This forward export does not remove inverse weights from the training checkpoint.

The raw export reproduced an existing intermediate-shape annotation problem: ORT tried to reuse a CCS tensor buffer with 63 versus 64 residues. A separate runtime copy was created, preserving the original artifact and removing only the 15 intermediate `graph.value_info` annotations. ONNX validation passed. The same ORT CPU session then ran all four real fixtures sequentially with all three outputs finite. Each MS2 output has shape `[1, 63, 8]`. This is an operational export check, not numerical equivalence to the original checkpoint or recovered quality. The native exporter itself has not been patched.

Runtime copy SHA-256: `254670050cec5574abbdcf9a620648f3a799da74c9f368a435d1e536e6375770`.

Local artifacts: `/home/singjc/.jcode/scratch/cmp/ms2_head_pilot_20261218/export_preflight/`, including `runtime_preflight.json`, untouched native export, checkpoint, and `onnx-runtime-safe/`.

## Already-trained tiny-smoke cohort diagnostic

The operational runtime copy was also evaluated on all **11,647 precursor records**, with RT/CCS/MS2 jointly requested, batch size 32 with length buckets, one worker and one intra-op thread. No new training was performed for this diagnostic. It is **not** the halted, historical-TRAIN-filtered pilot. The earlier smoke subset's overlap with this cohort was not independently excluded, so these are diagnostic scores, not a clean held-out generalization claim.

| Metric | Original deployed student | ctx0 after two-cycle smoke | Gate |
|---|---:|---:|---|
| Observed first-four-channel MS2 mean cosine, n=4,552 | 0.897674 | 0.736679 | FAIL, drop 0.160995 > 0.002 |
| Raw harmonized-frame RT MAE, n=6,119 | 3.177838 | 3.332144 | FAIL, increase 0.154306 > 0.05 |
| CCS MAE, n=2,048 | 11.319886 | 11.998429 | FAIL, increase 0.678543 > 0.2 |
| One complete joint-inference pass | 38.765 s | 37.206 s | Not a reliable speedup estimate |

The scorer independently reproduces the original MS2 reference score of 0.8976741478351661. No prediction identities were silently intersected, no targets lay outside the cohort, and every property failed its declared accuracy gate. The original checkpoint was supplied as both `original` and `baseline` to the scorer: **this is not a same-trained baseline comparison**. The trained ctx0 smoke score is higher than the untrained bypass's 0.657685, but without a matched training baseline it does not establish the cause or sufficiency of recovery. Joint training can change RT/CCS through shared components even when their heads and normalization are retained. Preserving the joint interface does not guarantee unchanged outputs.

The timing is one sequential original-then-candidate pass on a drifting host, not paired repetitions. It cannot justify a production speed claim. The candidate is rejected irrespective of this timing, and two cycles cannot rule out recovery with a correctly controlled longer experiment. Raw predictions, `timing.tsv` and `accuracy_diagnostic.json` are in `/home/singjc/.jcode/scratch/cmp/ms2_head_pilot_20261218/smoke_cohort_diagnostic/`.

## Regression commands

```bash
cd scripts/foundation_distill
python3 -m unittest -v test_ms2_head_smoke test_ms2_head_pilot test_ms2_head_pilot_summary
cd ../foundation_onnx
/path/to/onnx-python -m unittest -v test_ms2_ablation test_ms2_affine_reuse test_ms2_pilot_scoring
bash -n ../foundation_distill/ms2_head_pilot.sbatch
```

Final regression run: **24 Python tests passed** (11 preparation/summary, 13 ONNX/scoring), both launcher syntax checks passed, and `git diff --check` passed. Remote inspection confirmed the failed pilot preparation left no output directory and no MS2 pilot job was active. Other sessions' scheduler jobs were not modified.

PyYAML is required for preparation/summary tests. ONNX, NumPy and ONNX Runtime are required for ONNX tests. Tests use `unittest`, not pytest. The prior complete Rust training module test run passed 35 tests, including normalization compatibility, teacher-frozen distillation and the small-corpus manifest contract.
