# Foundation model

## Purpose

The foundation model predicts three peptide properties:

- retention time (RT)
- collision cross section (CCS)
- MS2 fragment intensities

The full model trains from scratch. A compact student can optionally use the full model as a frozen teacher for RT, CCS, and MS2 distillation. The default training recipe keeps distillation disabled.

Two opt-in knobs support small-student experiments:

- `distillation.embedding_weight` (requires `teacher_checkpoint`) adds a relational loss that matches the student's normalized residue self-similarity matrix to the teacher's (`loss::residue_relational_distillation_loss`). The comparison lives in `[L, L]` space, so a narrower student (for example `model_dim` 160) distils from a wider teacher without projection parameters. It adds no inference cost.
- `normalization_checkpoint` freezes RT/CCS target normalization from an existing checkpoint (for example the teacher) instead of refitting on TRAIN.

## Architecture

A shared peptide encoder produces pair representations. Three task heads use these representations:

- RT head for intrinsic peptide retention time
- CCS head for mobility prediction
- MS2 head for fragment presence and intensity

The model supports these opt-in features:

- harmonized RT targets
- CCS length and mass features
- MS2 fragment tokens
- per-epoch checkpoints
- deterministic initialization and resume

The default settings keep the base model behavior.

### Charge-invariant RT (`model.peptide.charge_invariant_rt`)

RT is set by chromatography, which happens before electrospray ionization. RT must not
depend on the precursor charge, the m/z, the NCE or the instrument. In the historical pair
backbone, the CCS and MS2 task tokens carry that precursor context into the shared
interaction trunk. Full attention then spreads the context into the RT token and into every
residue embedding. In the measured case, changing charge 2 to 3 moved student RT by 2-4 min
on average, and by up to 28 min.

To turn on isolation, set this in the training config:

```yaml
model:
  peptide_backbone: residue_pair_task_tokens
  peptide:
    charge_invariant_rt: true
```

With the flag set:

- An additive `-1e4` attention bias stops the RT, global and residue queries from attending
  to the CCS and MS2 task keys. Pair updates combine only positions `i` and `j`, so these
  tokens and their mutual pair entries stay context-free. The precursor context fuses only
  into the CCS/MS2 tokens, the CCS/MS2 heads and the MS2/mobility specialists.
- The RT specialist receives an all-zero (absent) scalar context.
- RT output, `rt_embedding`, the global embedding, the residue embeddings and the
  residue-residue pair block are bit-identical across contexts. Tests check this natively,
  and an ONNX Runtime check covers the exported graph.
- `predict_batch` and the batch-prediction YAML accept rows without a charge. Those rows
  return RT only. CCS, MS2 and inverse scoring still need a charge.
- The export manifest records `rt_precursor_context_invariant: true`.

The flag adds no parameters. A historical checkpoint can therefore warm-start under it, but
the model must be retrained before its outputs are meaningful. When the flag is off, nothing
changes: legacy configs and manifests serialize byte-identically, and a golden test pins the
legacy forward pass to `origin/develop`. The flag requires the `residue_pair_task_tokens`
backbone.

#### Inference: run the trunk once per peptide?

Today the exported ONNX graph is one fused trunk-plus-heads graph. It takes all 13 inputs,
so it still runs once per (peptide, charge) row. With the flag, a consumer can already
compute RT once per peptidoform with any context (absent is fine) and reuse it for every
charge. A trunk/head graph split is feasible but is not implemented yet. The work splits in
two:

- Trunk graph, run once per peptide. Atom graph, residue embedding, pair initialization,
  and all interaction layers for the RT, global and residue tokens. Outputs: RT, the residue
  embeddings, the residue-residue pair block, and the per-layer context-free hidden states
  (the keys and values the context tokens attend to).
- Head graph, run once per charge. It recomputes only the two context tokens (CCS, MS2)
  and their pair rows and columns through each interaction layer, against the cached trunk
  states. The cost per layer is `O(L)` instead of `O(L^2)`. It then runs the CCS head, the
  mobility specialist and the MS2 specialist.

With the masked design, the CCS and MS2 tokens stay inside the trunk. So the head graph
must replay those two token rows layer by layer. A full re-architecture would move all
context fusion after the trunk, so that the head graph only consumes final embeddings. That
is a breaking change that requires retraining.

## Training

The current recipe uses the research curriculum for 60 epochs:

- AdamW optimizer
- learning rate 2e-5
- 500 warm-up steps
- cosine decay to 0.1
- gradient clipping at 1.0
- three independent seeds

The training data and split remain fixed for model comparison.

## Validation

Validation uses one fixed scorecard and three seeds. The measured minimum detectable effects are:

| Task | MDE |
| --- | ---: |
| RT MAE | 0.58 |
| CCS MAE | 2.28 |
| MS2 cosine | 0.124 |

Lower is better for RT and CCS. Higher is better for MS2.

Current validation means:

| Model | RT MAE | CCS MAE | MS2 cosine |
| --- | ---: | ---: | ---: |
| Historical v0.52 | 3.319 | 11.24 | 0.909 |
| Unified, harmonized RT | **3.230** | 10.63 | **0.921** |
| Unified, CCS exposure and length/mass | 3.362 | **9.88** | 0.918 |
| Unified, length/mass only | 3.277 | 10.67 | **0.921** |

The harmonized-RT model is the current balanced model. The CCS-exposure model has the best CCS score. The trained checkpoints are stored outside Git.
