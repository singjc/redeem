# dquartic v2 design: one model for targeted and discovery deconvolution

Status: implemented and benchmarked on Codon. Conclusion (see "1-step vs N-step conclusion"):
iterative interference diffusion gives no gain over the one-shot model, so run with `sample_steps = 1`.

## What the current model can and cannot learn

Current model (`src/model.rs`): one query precursor per sample. Tokens are the MS2 tracks of
its window, the MS1 tracks around it and one precursor token. The head predicts, per MS2
(track, cycle), the share that belongs to the query. Library fragments enter as a per-track
hint (`ms2_lib`) and a fixed prior on the logits.

Labels (`src/window.rs`):

- `pair`: adjacent 2 Th windows summed into a virtual wide window. Target = share from the
  narrow window(s) that isolate the precursor.
- `overlay`: the precursor's windows plus the same windows `shift` s later. Target = share from
  the unshifted copy. With a library, `peptide_target` narrows "own" to the peptide.

Consequences:

1. The `pair` label is "this signal survives a 2 Th isolation", not "this signal is from this
   precursor". All precursors in one 2 Th window get the same target, so the model cannot learn
   to separate them from these labels. Separation below 2 Th has to come from elution shape,
   isotope pattern and (diaPASEF) ion mobility, and nothing supervises it.
2. Queries are deconvolved independently. Two candidates can both claim the full intensity of
   one fragment. Nothing forces the shares of a peak to add up to the observed intensity.
3. The library hint is attached to MS2 tracks and has a fixed logit prior. With wrong
   candidates the hint matches some tracks by chance and the model trusts it: 12.4% entrapment
   on Sage candidates with the library model, 3.3% without it (1.8% with negatives training).
4. Diffusion used Gaussian noise on shares or on the own map. Removing Gaussian noise is
   denoising, not separation. Measured: eps 0.30 vs deterministic 0.707 narrow val cosine.
5. No ion-mobility axis.

## Inputs: raw map always, targeted information as optional, droppable hints

| Input | Always present | Role |
|---|---|---|
| Raw MS2 tracks of the window (`[track, cycle]`, later `[track, cycle, mobility]`) | yes | The evidence. The only thing intensity can be assigned from. |
| Raw MS1 tracks around the window | yes | Isotope pattern and elution of every candidate. |
| Candidate tokens: m/z, charge, apex RT (and mobility) | yes | From run MS1 features (discovery) and/or library queries (targeted). |
| Library fragment hints per candidate: m/z, predicted relative intensity | no | Attached to the candidate token, not to the MS2 tracks. Cross-attention lets the candidate look for its fragments. |
| Targeted extracted traces for library fragments with no detected track | no | Extra MS2 tokens flagged `extracted`, so weak predicted fragments can still be scored. Never given a label of their own. |

Rules for hints during training:

- Drop all hints for a candidate with p = 0.5 (one model serves both modes).
- Replace hints with a decoy peptide's fragments with p = 0.2, target unchanged. The model must
  learn that a hint counts only when the raw data agrees.
- No fixed logit prior from the library. Its effect must be learned and can be zero.

## Model: all candidates in a window, competing for each peak

```
raw MS2 tokens  <->  raw MS1 tokens  <->  candidate tokens (+ hint tokens per candidate)
                                   |
             per MS2 (track, cycle): softmax over [candidate_1 .. candidate_K, unassigned]
             per candidate: presence logit
```

- Shares of a value over all candidates plus `unassigned` sum to 1. Candidates compete, and no
  candidate can be given more intensity than was observed.
- `unassigned` absorbs noise, precursors outside the candidate list and ions that are not
  peptide fragments.
- Presence per candidate replaces the current "own intensity fraction" as the absent-query
  score.
- Attention cost stays sub-quadratic in MS2 tracks: tracks attend to candidates and MS1, not to
  each other (same pattern as now).
- Cross-window context: a candidate near a window edge appears in both windows, with one
  presence and spectrum per window, merged at export.

Discovery = candidates from MS1 features only. Targeted = feature candidates plus library
queries, with hints. A library query that is not seen should get low presence and leave
intensity to the other candidates or `unassigned`.

## Labels: synthetic mixing with known sources

Ion counts add, so summing scans with a known source gives exact per-source labels:

| Generator | Mixes | Label resolution | Needs |
|---|---|---|---|
| `pair` (exists) | adjacent narrow windows at the same RT | per narrow window | narrow-window run |
| `overlay` (exists) | own windows + the same windows `shift` s later | per copy | any DIA run |
| `mix` (`window::mix`) | a clean source window + K donor windows (other m/z, other RT), each scaled by `alpha_k` | per donor | any DIA run |

`mix` gives an adjustable interference level (sum of `alpha_k`), works on non-human runs and
diaPASEF, and produces training samples where the target candidate set is known per source.
Inside one source window, precursors are still not resolved. Two ways to get precursor-level
labels, both for training only:

1. Narrow source windows (2 Th or narrower) and confident single-precursor IDs (q <= 0.01,
   no second ID within the window and RT tolerance) from the narrow run.
2. Matched fragments of confident IDs (`peptide_target`), with unmatched peaks left as
   `unknown`, excluded from the loss instead of labelled not-own.

The circularity risk (labels from the same search engine that scores the output) is accepted
for training labels only. Evaluation always uses entrapment, never these labels.

## Diffusion: interference is the noise

The original dquartic called the not-own part of the window (window - own) the "noise". Keep
that meaning and drop the Gaussian noise:

- Forward process: `x_t = x_0 + sum_k alpha_k(t) * donor_k`, `alpha_k(0) = 0`, increasing in t.
  `x_0` is the clean source window. This is a deterministic, non-Gaussian degradation (as in
  cold-diffusion-style models) and the training data come directly from `mix`.
- The network sees `x_t`, t and the candidates and predicts the interference component
  (`x_t - x_0`), i.e. "predict the noise". `x_0` estimate = `x_t` - predicted interference,
  clamped to `[0, x_t]` per value.
- Sampling: start at the observed window. Its interference level is unknown, so either a
  small head estimates the start t, or sampling always starts at t = 1. Remove a fraction of the
  predicted interference per step, re-predict. Shares of each candidate are recomputed each
  step, so an assignment made for one candidate changes what is left for the others.
- Stochastic sampling (Gaussian noise added only to the assignment logits, small, per step)
  gives several plausible separations. Per-peak variance across samples is an ambiguity
  score, usable as a search rescoring feature.

Expected gain is on shared and coeluting fragments and on presence calibration, not on mean
cosine for clean precursors. Diffusion stays only if it beats a deterministic refiner with the
same number of steps and the same inputs.

### Concrete formulation for the joint model (to agree before coding experiment 3)

The joint model already outputs, per MS2 (track, cycle), shares over K candidates plus
`unassigned`. Two places diffusion can act:

| | A. Data space (interference mixing) | B. Assignment space (shares) |
|---|---|---|
| x0 | clean source window | true shares (per source; split inside a source free) |
| x_t | x0 + sum_k alpha_k(t) donor_k (`window::mix`) | shares moved from x0 toward an uninformed assignment (uniform, or the deterministic pass) by t |
| "noise" the network predicts | donor intensity per value | mis-assigned mass x_t - x0 |
| labels | exact for any DIA run, any species, diaPASEF | as now: narrow windows only |
| sampling | start at the observed window, unknown t | start at uniform shares, refine in N steps, conditioned on the raw window |

Recommendation: B for the sampler, A for the training data. Train the refiner on B with t
drawn per sample, on inputs built by A at random interference levels, so the conditioning
window covers clean to heavily mixed cases. Diffuse per (track, candidate), the
intensity-weighted mean over cycles, not per (track, cycle): the old model's comment records
that per-cycle noise averages out over T copies and leaks the answer. Inference: 4-8 steps,
several stochastic samples, per-peak share variance exported as an ambiguity column.
Control: the same network with the same steps and no noise (deterministic refiner).

Decision needed: whether the research goal is the original dquartic map diffusion (A as the
sampler: generate the clean map) or assignment refinement (B). A keeps the original framing;
B is cheaper and matches what the joint model outputs.

## Experiments, in order

| # | Change | Compared with | Pass criterion |
|---|---|---|---|
| 0 | `mix` generator + unit test: sum of per-source labels = observed intensity | - | exact on synthetic runs (done: `window::tests`; donors from other runs not yet) |
| 1 | Joint candidate model, deterministic, no hints | `runs/train_56576931` | discovery peptides at 1% FDR >= 40,390 with entrapment <= 1.0% on the 8 Th run (implemented: `train-joint`, `deconvolve-joint`; not yet trained). Note: `56576931` was trained with library-narrowed peptide targets (`--peptide-target 0.8`) and overlay on wide stores; the joint model uses window-level labels on narrow stores only, so labels and data differ as well as the architecture. |
| 2 | + hints with dropout and decoy hints | 1 | targeted mode gains, discovery mode unchanged, entrapment with wrong candidates (Sage q <= 0.1 list) <= discovery-mode level (implemented: `train-joint --library --hint-dropout 0.5 --decoy-hint 0.2`, `deconvolve-joint --library`; hints enter as candidate features, a per-track feature and a logit bias whose weight starts at 0; validation reports both modes) |
| 3 | + interference diffusion, N steps | deterministic refiner, N steps | more peptides at equal entrapment, or lower entrapment at equal peptides |
| 4 | + ion mobility | 1-3 on diaPASEF | same benchmark on a timsTOF run |

Held-out sets: PXD046285 (Astral, human, 8 Th + 2 Th), one non-human DIA run, one diaPASEF
run. Every run reports targeted and discovery mode, peptides at 1% FDR, entrapment share,
precursor-feature recall (features with a confident ID / IDs with a feature), and runtime.

## Open questions

- Experiment 1 as implemented (`src/joint.rs`): candidates in training are the 1% FDR
  identifications of the narrow run inside the block's m/z range and RT span, plus absent ones
  (identifications of the same m/z range eluting > 120 s away, placed at a random RT). The
  share label is per narrow window, so two identified precursors in one narrow window are
  free to split its signal, and unidentified precursors' signal is assigned to the
  identified ones of their window. At inference, MS1 features play the role of the
  identifications; whether training on identifications transfers to feature candidates is
  the first thing the benchmark tests.
- CPU smoke test on one real Astral 2 Th store (ci_astral_2th_mixed run 01, 69,690
  identifications), 400 steps, dim 64, 2 layers, merge 4/8, 24 candidates: validation blocks
  held 23.8 candidates (19.8 present, so the cap of 24 was hit; default now 64) and only 3.9% of
  MS2 intensity came from windows without a candidate. Loss 2.66 -> 2.25, presence present /
  absent 0.84 / 0.73, cosine for candidates alone in their window 0.31 -> 0.40 (raw window
  0.43, 101 candidates). Too short to judge; it shows the pipeline runs end to end, not that
  the model works. `deconvolve-joint` on the same store wrote 3,484 pseudo-spectra (1/20 of
  the identifications as candidates) in 48 s on CPU.
- Candidate budget per window K: MS1 features on Astral give ~260k queries per run. K per
  window is set by feature density; a cap (e.g. 64) with feature-intensity ordering keeps memory
  bounded.
- Whether candidates should be per window (simple) or per precursor across windows (better for
  staggered and variable windows).
- Mobility binning for diaPASEF: per-frame tracks vs mobility as a track feature.

### First Option B GPU comparison

Train the learned deterministic and noise-predicting refiners on the same held-out split,
with the same architecture budget, optimizer step cap, and number of refinement passes.
Start with one sample per block in both arms. Treat a multi-sample diffusion ensemble as a
separate, higher-cost uncertainty experiment, not as the compute-matched comparison.

For the initial discovery test, reuse the exact 8 Th PXD046285 MS1 feature list and the
existing raw-window and direct Sage searches. Report peptide counts at 1% spectrum q,
entrapment share, and runtime. The existing single-query, no-library model is an external
reference, not a controlled diffusion comparison. This first test alone cannot establish
transfer to non-human data, diaPASEF, or library-targeted queries.

The first GPU pair uses 3,000 optimizer steps, four refinement passes, and one sample
per block on Codon. The sampler predicts Gaussian epsilon on intensity-weighted
per-track assignment corrections. Reconstruction is supervised on source-window sums,
not individual candidates within a source. The noise-free control learns a correction
without Gaussian corruption. Both apply corrections to the original cycle logits and
renormalize across candidates and `unassigned`. The dataset remains real narrow-to-wide
pairs for this first comparison. Donor augmentation is a separate experiment.

Slurm: plain joint baseline `59498259` (search `59498414`), learned deterministic
`59500737` (search `59500738`), and epsilon `59500739` (search `59500740`). The
matched pair and searches use pinned code `4e2494f` and depend on build `59500736`.

### First Option B results (PXD046285 8 Th, MS1-feature candidates, peptides at 1% q)

| Run | Val per-window cosine (raw 0.376) | Sage peptides (entrapment) | Model-only peptides (entrapment) |
|---|---|---|---|
| Joint baseline, batch 16 (`59498259`) | 0.452 | 25,475 (1.1%) | 4,399 (5.4%) |
| No-noise refiner, batch 4 (`59500737`) | 0.426 | 23,015 (1.2%) | 3,596 (6.3%) |
| Epsilon refiner, batch 4, noise 2 (`59500739`) | 0.291 | 6,284 (0.8%) | 127 (41%) |

References on the same candidates: raw window 8,611 (1.2%), direct Sage 33,269 (3.0%),
single-query no-lib model `56576931` 40,390 (1.0%). All three joint runs are 3,000 steps
(about 1/3 of one epoch), so none is converged, and the joint baseline still trails the
single-query model by 15k peptides. The epsilon arm fails: it was below raw at
initialisation (0.349) and fell further. Likely causes in this implementation: the sampler
divides by alpha(1) = 0.1 at the first step (10x error amplification at sigma 2 in log-share
space), and the refiner scores each (track, candidate) from 5 scalars with no view of the
competing candidates. Batch 4 vs 16 also confounds control vs baseline. Next: a refiner
that attends over candidates per track, a variance-preserving schedule started from the
deterministic pass, matched batch size, and longer training.

## Interference diffusion (replaces the Option B Gaussian refiner)

Goal: raw DIA window in, one clean pseudo-spectrum per precursor out, with diffusion doing the
separation. The noise is the interference itself (co-isolated precursors and background), not
Gaussian noise on assignment logits. This is cold diffusion (Bansal et al. 2022) in
assignment space, with the observed window as the fully degraded state.

### State and forward process

Per block, per MS2 value (track n, cycle c) and candidate k, the state is the fraction of the
observed intensity I[n,c] currently attributed to k:

    a_k(t) = s_k + t * (1 - s_k),   t in [0, 1]

- s_k: clean share of k. Labels are per source (narrow window), so for a present candidate
  s_k = y_src(k) (the summed share of its source); absent candidates have s_k = 0, so a_k = t.
- t = 1: a_k = 1 for every candidate, i.e. each candidate's map is the whole observed window.
  Inference starts here, from real data, not from random noise.
- t = 0: each candidate's map is its own signal only.

### Network

The joint candidate model, conditioned on (a, t):
- t embedding added to track and candidate tokens.
- per-(n, c, k) features of the current state (a_k, plus the candidate's current estimated
  XIC / spectrum cosine with its MS1 XIC) enter the track-candidate logits, so each
  candidate's assignment depends on the current estimates of all competing candidates
  through the softmax over candidates + unassigned.
- Output (x0-prediction): clean shares over K candidates + unassigned, as now. Shares sum to
  1 per value, so pseudo-spectra never exceed the observed intensity.

### Training

t ~ U(0, 1) per sample, with probability 0.25 of t = 1 (the one-shot case). Input state from
the labels as above, loss = the existing source-level cross-entropy (`joint_loss`) on the
predicted clean shares plus presence BCE. No candidate-level labels inside a source.

Interference augmentation (Option A data): with probability `--mix-prob`, 1 to `--max-donors`
donor windows (same store at a distant RT, or another store) are added to the block as extra
sources at a random scale (`--donor-scale`, e.g. 0.3..1.5). Donor sources have no candidate,
so their intensity is labelled `unassigned`. Exact labels for any interference level.

### Sampling (cold diffusion, Bansal et al. Algorithm 2)

    a = 1;  for i = N..1:  t = i/N, t' = (i-1)/N
        s_hat = model(a, t)                 # clean shares (K + unassigned)
        a = a - D(s_hat, t) + D(s_hat, t')  # D(s, t) = s + t (1 - s), candidates only
    output: s_hat of the last step

N = 1 is exactly the one-shot model, so 1-step vs N-step runs from the same checkpoint are the
diffusion test. Optional `--noise` on a plus several samples gives per-peak share variance
(`ms2_share_sd`).

### Interfaces (src/joint.rs)

- `JointConfig { ..., diffusion: bool (serde default false), sample_steps: usize (default 8),
  noise: f32 (default 0) }`. Old configs (with or without `refinement_*`) still load; when
  `diffusion` is false the model creates no new variables, so old checkpoints load unchanged.
- `JointModel::forward(&b)` unchanged (one-shot, no state).
- `JointModel::forward_t(&b, state: &Tensor /*[B,N,T,K]*/, t: &Tensor /*[B]*/) -> JointOut`.
- `pub fn corrupt(b: &JointBatch, t: &Tensor) -> Result<Tensor>`: label-derived a(t) `[B,N,T,K]`.
- `JointModel::train_loss(&b, presence_weight) -> Tensor` (samples t when `diffusion`).
- `JointModel::infer(&b, steps, samples, seed) -> (JointOut, Option<Tensor /*[B,N,K+1] var*/>)`.
- `evaluate_joint(model, val, dev, presence_weight, steps)`.
The Option B Gaussian refiner (`refiner`, `predict`, `track_share` sampling) is removed.

### Ownership for the implementation swarm

- `diffusion-core`: src/joint.rs model, loss, `corrupt`, `forward_t`, `infer`,
  `evaluate_joint`, removal of the Option B refiner, unit tests in joint.rs.
- `interference-data`: donor mixing in a new src/joint_mix.rs (uses `window::Part`/`Donor`),
  and src/train_joint.rs (loader, `--diffusion`, `--mix-prob`, `--max-donors`, `--donor-scale`,
  `--sample-steps`, `--noise`, default batch 16, `steps.tsv` for TrackIO, validation at 1 and
  N steps every epoch).
- `inference-eval`: src/deconvolve_joint.rs (`--steps`, `--samples`, `--noise`, defaults from
  config), scripts: evaluate one checkpoint at several step counts on held-out PXD046285 8 Th
  and a summary table (peptides at 1% q, entrapment, model-only, runtime).
Validation: Codon only (`scripts/codon_check.sh`), no local cargo builds.

### Tests to pass before GPU runs

1. `corrupt` gives a = 1 at t = 1, the source share at t = 0, t for absent candidates.
2. `infer` with 1 step equals `forward_t` at t = 1; N steps are deterministic with noise 0;
   shares normalised; padded candidates get nothing.
3. Donor mixing: donor intensity is labelled unassigned exactly; source labels unchanged.
4. Old plain checkpoint config loads and runs `infer`.
5. Toy: a two-candidate overlapping window where N steps beats 1 step after training (the
   point of the method; if this fails, stop before GPU).

### Runs

- Prerequisite: plain joint model, batch 16, 2 epochs (`59546507`, Sage `59546508`), must
  approach the single-query model (40,390 peptides at 1% q) before the comparison is meaningful.
- Diffusion model initialised from that checkpoint (`--init`), same data plus donor mixing,
  evaluated at 1, 4 and 8 steps on held-out PXD046285 8 Th.

### Implementation status (4364e95)

- Tests 1 to 5 pass on Codon (full suite 13 passed, 1 ignored: the legacy Option B test).
- The network adds a per-candidate state summary: cosine of the candidate's current estimated
  XIC (sum over tracks of intensity times state) with its MS1 XIC, and its share of block
  intensity, projected to the candidate token. All diffusion-only variables (time MLP output,
  state scalars, summary projection) start at zero, and `--init` loads a plain checkpoint while
  leaving them at init, so the warm-started model starts as the plain model.
- Test 5 toy (two candidates share a fragment, separable by elution; 200 AdamW steps, dim 16),
  held-out `cosine_src`, four independent runs:

  | steps = 1 | steps = 8 |
  |---|---|
  | 0.9462 | 0.9570 |
  | 0.9720 | 0.9772 |
  | 0.9899 | 0.9922 |
  | 0.9774 | 0.9789 |

  8 steps beat 1 step in every run, by 0.002 to 0.011. The gain is small and the toy is near its
  ceiling, so this clears the gate but says little about size on real data.

- Queued after the baseline (build `59548560`), matched fine-tunes from
  `runs/train_joint_59546507/best.safetensors`, 1 epoch, batch 16, lr 3e-4, mix-prob 0.5:
  plain `59548576` (eval `59548578`) and diffusion `59548577` (evals at 1/4/8 steps
  `59548579`/`59548580`/`59548581`). The plain fine-tune controls for the extra epoch and the
  donor mixing, which the baseline build (4e2494f) did not have.

### Step count (1db35b0)

The original Gaussian dquartic needed 500 to 1000 denoising steps. Here the state is continuous
in t (trained with t ~ U(0, 1)), so any step count can be used at inference without retraining.
The sampler now detaches each step (1000 chained steps overflowed the stack on drop).

Toy sweep (`design_step_sweep`, 6 training blocks, 3 held-out, 400 steps, three random inits
per setting), held-out `cosine_src` at 1 / 8 / 128 / 1000 steps:

| training | run 0 | run 1 | run 2 |
|---|---|---|---|
| plain cold | 0.974 / 0.979 / 0.980 / 0.980 | 0.968 / 0.971 / 0.972 / 0.972 | 0.926 / 0.921 / 0.918 / 0.918 |
| self-cond 0.5 | 0.973 / 0.977 / 0.978 / 0.978 | 0.957 / 0.946 / 0.943 / 0.942 | 0.949 / 0.940 / 0.937 / 0.937 |

Every curve is flat by about 128 steps (the sampler approaches its continuous-time limit). Whether
more steps help or hurt depends on the init, so the toy cannot answer the question. `--self-cond`
(corrupt the model's own detached one-step prediction instead of the truth, so small-t states
are not copyable) showed no toy benefit and is tested on real data as a separate arm.

Real-data sweeps on 20 labelled validation batches at 1, 2, 4, ..., 512, 1000 steps
(`train-joint --epochs 0 --init ... --sweep-steps`, writes sweep.tsv), build `59549725`:
- diffusion arm `59548577` -> sweep `59549745`
- self-cond 0.5 arm `59549746` (Sage evals at 1/4/8 steps `59549748`-`59549750`) -> sweep `59549747`

### Long plain baseline (59546507) result

Batch 16, 2 epochs (60,832 steps, 32.8 h on one A100). Narrow-window validation improved a lot:
per-window cosine 0.430 -> 0.520 -> 0.591 (raw 0.376), per-candidate 0.529, absent-candidate
intensity 0.005. Held-out PXD046285 8 Th Sage, MS1-feature candidates, peptides at 1% q:

| min-share | peptides | entrapment | model-only (entrapment) |
|---|---|---|---|
| 0.05 (default) | 17,367 | 1.1% | 1,646 (9.5%) |
| 0.01 | 16,957 | 1.0% | 1,341 (10.3%) |
| 0.0 | 17,278 | 1.1% | 1,269 (11.7%) |

Short 3,000-step baseline: 25,475. Single-query model: 40,390. Direct Sage: 33,269.

Longer training made the held-out search worse while the in-distribution metric rose. It is not
the peak threshold (all three thresholds agree, and 4364e95 reproduces the 4e2494f number). 55% of
pseudo-spectra are empty at 0.05: the model concentrates each fragment on few candidates. Training
blocks are synthetic: 4, 8 or 12 adjacent narrow windows merged (`--merge 4,8,12`), and real
wide-window stores are dropped (`--max-window`). In a merged block each narrow window is its own
acquisition, so a candidate's fragments still carry its source window's scan timing and intensity
pattern; in a real 8 Th window every precursor shares every scan. Longer training likely exploits
that merge artefact, which makes confident wrong assignments on real wide windows. Candidate fixes:
train on real wide-window stores (labels from narrow runs of the same sample are not available, so
this needs a different target), or make merged blocks indistinguishable from real wide windows
(re-bin all source scans onto one shared cycle grid with matched noise). Early stopping on a
held-out wide-window search, not narrow validation, is the cheap guard meanwhile.
The queued fine-tunes are still a matched test:
plain and diffusion both start from this checkpoint with donor mixing.

### Matched fine-tune results (60235673-684)

Three arms fine-tuned one epoch (30,416 steps) from the long plain baseline with donor mixing,
then each ran discovery evals and a 1 -> 1000 step sweep as `afterok` dependents:
plain `60235673` (eval `60235676`), diffusion `60235674` (evals `60235677`-`60235679`, sweep
`60235683`), self-cond 0.5 `60235675` (evals `60235680`-`60235682`, sweep `60235684`). All 12
jobs COMPLETED (exit 0). Epoch-1 narrow-window validation, per-window cosine (raw 0.369):

| arm | per-window cosine | cosine (unique) |
|---|---|---|
| plain `60235673` | 0.766 | 0.731 |
| self-cond `60235675` | 0.704 | 0.647 |
| diffusion `60235674` | 0.583 | 0.566 |

Held-out PXD046285 8 Th Sage discovery (MS1-feature candidates, peptides at 1% q), self-cond
evals `60235680`-`60235682`: pseudo-spectra 15,341-16,560 peptides at 0.009 entrapment share,
vs direct Sage 33,269 at 0.030; plain eval `60235676` gave 16,708 at 0.009. No arm beats the
direct wide-window search on count, but all hold entrapment ~3x below it.

### 1-step vs N-step conclusion (real-data sweep, 20 val batches, per-window cosine)

| steps | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 | 256 | 512 | 1000 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| diffusion `60235683` | 0.7204 | 0.6954 | 0.6474 | 0.5995 | 0.5771 | 0.5684 | 0.5634 | 0.5599 | 0.5576 | 0.5563 | 0.5556 |
| self-cond `60235684` | 0.7423 | 0.7472 | 0.7425 | 0.7320 | 0.7220 | 0.7149 | 0.7082 | 0.7000 | 0.7021 | 0.7069 | 0.7093 |

**N steps do not beat 1 step on real data.** The diffusion arm is monotonically worse with more
steps (0.7204 at 1 -> 0.5556 at 1000). The self-cond arm is essentially flat, peaking at 2 steps
(0.7472) and never clearing its own 1-step value by more than ~0.005. This matches the toy sweep
(flat by ~128 steps) and the pass criterion in experiment 3 (row 3 of the table above) is not met:
iterative interference refinement gives no gain over the one-shot model, so the one-shot
(`sample_steps = 1`) model is the one to use. Step cost roughly doubles per tier (512 ~ 9,000 s,
1000 ~ 17,600 s of inference), so extra steps are pure overhead here.

## Rethink: why iteration did not help, and two replacements

### Diagnosis (from `src/joint.rs`)

1. **No new information per step.** The network sees the full raw window at every step; only the
   scalar state a[n,c,k] changes. At t = 1 the state is all ones (no information), so step 1 is
   the one-shot model and later steps can only re-read its own guess. The interference lives in
   the input (donor mixing), not in the trajectory.
2. **Teacher leakage, then exposure bias.** Training builds the state from the true shares
   (`interpolate(clean, t)`), and the state enters the logits directly
   (`state*w1 + log(state)*w2`). At small t the input is nearly the answer, so the model learns to
   copy it. At inference the state is its own prediction, so it copies its own errors; more steps
   spend more time at small t, and the output is taken from the smallest t. Self-conditioning
   (corrupt the model's own guess instead of the truth) turned the falling curve flat, which
   supports this.
3. **The objective never rewards refining.** Same x0 target at every t; 75% of samples have
   t < 1 with the answer partly leaked, so only t = 1 trains deconvolution, and diffusion training
   also weakens the one-shot model.
4. **The metric favours the one-shot model.** Cosine to a soft target is maximised by the
   posterior mean. Iteration or sampling can only show value on ambiguous assignments (shared
   fragments of co-eluting precursors) and in identifications, not in mean cosine.

Note: epoch validation of the diffusion arms used `sample_steps = 8` (config.json), so their
0.583 / 0.704 are 8-step numbers; the plain model was never run on the sweep set.

### Diagnostics before new GPU training

- D1 teacher-forced state: evaluate the diffusion checkpoint with the true-share state at
  t in {0.1, 0.25, 0.5}. Near-perfect cosine confirms the copy shortcut.
- D2 plain on the sweep set: the plain fine-tune on the same 20 validation batches, so 1-step
  diffusion, self-cond and plain are compared on one set.

Results (D1 `60903446`, D2 `60903447`; 20 validation batches, 2,482 windows, per-window cosine;
raw-window baseline 0.3785):

| Model / state | Per-window cosine |
|---|---|
| Diffusion `60235674`, teacher state t = 0.1 | 0.9805 |
| Diffusion, teacher state t = 0.25 | 0.9859 |
| Diffusion, teacher state t = 0.5 | 0.9870 |
| Diffusion, teacher state t = 1 (pure prior, = 1-step sampling) | 0.7204 |
| Self-cond, best (2 steps; sweep `60235684`) | 0.7472 |
| **Plain `60235673`, one shot** | **0.7881** |

D1 confirms the copy shortcut: given a state built from the true shares, even half-way noised
(t = 0.5), the model returns them almost exactly (0.987). Its own first prediction (0.72) is far
from that, so at sampling time it copies its own errors. D2 settles the comparison on one set:
the plain one-shot model beats the best diffusion (by 0.068) and self-cond (by 0.041) setting.

### A. Recycling (iterative refinement trained on its own outputs)

AlphaFold-style recycling replaces the diffusion trajectory. No ground truth ever enters the
input, so there is nothing to copy except the model's own estimate, which is harmless (the fixed
point is at least the one-shot answer).

- Pass 0 is the plain model (`forward`). Pass r > 0 adds features of the previous prediction
  p = shares over K candidates + unassigned, all derived from the observation:
  - per (n, c, k): p_k and the share claimed by other candidates (1 - p_k - p_unassigned),
    projected into the logits;
  - per track: the unexplained fraction (intensity-weighted mean of p_unassigned over cycles);
  - per candidate: cosine of its reconstructed XIC (sum_n I p_k) with its MS1 XIC, cosine of its
    reconstructed fragment spectrum (sum_c I p_k) with its hint (predicted) spectrum when present,
    its share of block intensity, and the number of tracks it claims (> 0.1).
- Training: r ~ U{0..R}; r passes without gradient (stop-gradient between passes), one pass with
  gradient, loss `joint_loss` on that output. Cost about 1 + r/2 forwards, one backward.
- Inference: R passes (`--recycle R`), optional early stop when shares change < 1e-3.
- All recycle-only weights start at zero, so a model warm-started from the plain checkpoint
  (`--init`) starts exactly as the plain model.
- Pass criterion: per-window cosine rises from pass 0 to R on the sweep set, and held-out
  PXD046285 8 Th peptides at 1% q increase at equal or lower entrapment vs the matched plain
  fine-tune (same data, epochs, donor mixing).

### B. Stochastic sampling for uncertainty (diffusion as a confidence signal)

Use diffusion for what it is good at, sampling a posterior, and judge it by identifications.

- Noised self-conditioning on top of A: the recycled input is the previous prediction perturbed
  in logit space by Gaussian noise of level sigma, with sigma embedded like t was. Training draws
  sigma ~ U(0, sigma_max) on the model's own detached prediction (never the truth), so the model
  learns to denoise its own estimates and there is no leakage.
- Sampling: K chains, each starts from the pass-0 prediction, sigma annealed from sigma_max to 0
  over S steps with fresh noise per step (ancestral). Point estimate = mean of chains; uncertainty
  = per-peak share sd (existing `ms2_share_sd`), per-candidate presence agreement (fraction of
  chains with total share above a floor) and spectrum CV (intensity-weighted mean sd / mean).
- Use in FDR:
  - B1 filter: drop pseudo-spectrum peaks with sd / mean above a cut, and candidates with low
    agreement, before Sage.
  - B2 rescoring: Sage `--write-pin` on the pseudo-spectra, append presence, mean share, spectrum
    CV and agreement per spectrum, rescore with `redeem-scoring` (linear SVM). Control: the same
    rescoring without the uncertainty columns.
- Pass criterion: B2 with uncertainty beats B2 without it (peptides at 1% q at equal entrapment),
  and entrapment hits have higher spectrum CV than targets.

### Runs (after D1, D2)

All from `runs/train_joint_59546507/best.safetensors`, 1 epoch, batch 16, lr 3e-4, mix-prob 0.5,
matching the plain fine-tune `60235673`: A with R = 3; B = A + sigma_max 1.0. Evaluate A at
recycles 0..6 on the sweep set and on held-out Sage; evaluate B with K = 8 chains, S = 4 steps,
filter (B1) and rescoring (B2).

Submitted 2026-12-23 from pinned `experiments/02665132` (build `60903426`) by
`scripts/codon_submit_rethink.sh`. D1/D2 run in parallel with A/B rather than gating them (the
training is cheap relative to waiting).

| Job | What |
|---|---|
| 60903446 | D1: teacher-forced diffusion, `60235674`, t in {0.1, 0.25, 0.5, 1} -> teacher.tsv |
| 60903447 | D2: plain `60235673` on the 20-batch sweep set -> sweep.tsv |
| 60903448 / 60903449 | A train (R = 3) / sweep at passes 0..6: **failed** at warm start (`TensorNotFound recycle.track.weight`; loader only tolerated missing `diffusion_*`), dependents cancelled |
| 60903450 / 60903454 | A discovery at passes 0 / 3 (cancelled) |
| 60903455 / 60903456 | B train / sweep: **failed** the same way, dependents cancelled |
| 60903457 / 60903458 | B discovery at passes 0 / 3 (cancelled) |
| 60903459 | B chains (cancelled) |

Resubmitted after the loader fix from pinned `experiments/56e3defd` (build `60912974`,
`SKIP_DIAG=1`):

| Job | What |
|---|---|
| 60926601 / 60926602 | A train (R = 3) / sweep at passes 0..6 |
| 60926603 / 60926604 | A discovery at passes 0 / 3 |
| 60926605 / 60926606 | B train (R = 3, sigma_max 1) / deterministic sweep at passes 0..6 |
| 60926607 / 60926608 | B discovery at passes 0 / 3 |
| 60926609 | B chains: K = 8, S = 4, writes `*.uncertainty.tsv` (spectrum_cv, agreement) + PIN |

(The first resubmission, `60912975`-`60912985`, was cancelled 36 min into training: it had a
1-day limit, recycling trains at ~0.3 steps/s so one epoch takes ~26-28 h (the self-cond arm took
27.5 h), checkpoints are only written at epoch end, and the limit cannot be raised on a
submitted job. Resubmitted with 2 days, same pinned binaries.)

B1 and B2 are then post hoc on 60926609's outputs: filter on spectrum_cv / agreement, and
rescore with and without the two columns (`scripts/join_uncertainty_psms.py`, joined on Sage
`scannr` = MGF TITLE = precursor id). Stochastic chains are seed-reproducible on CUDA only
(candle cannot seed its CPU generator).

### A/B results (2026-12-25)

Both arms trained 1 epoch from `59546507` exactly like plain `60235673` (A `60926601` 27h14m,
B `60926605` 27h19m). Epoch-1 validation (1,024 windows): per-window cosine A 0.766, B 0.765,
plain 0.766.

Sweep set (2,482 windows, per-window cosine; plain one-shot 0.7881):

| Recycled passes | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|---|
| A (`60926602`) | 0.7875 | 0.7886 | 0.7886 | 0.7886 | 0.7886 | 0.7886 | 0.7886 |
| B deterministic (`60926606`) | 0.7878 | 0.7880 | 0.7880 | 0.7880 | 0.7880 | 0.7880 | 0.7880 |

Discovery, PXD046285 8 Th, peptides at 1% q (entrapment share):

| Model | Passes 0 | Passes 3 |
|---|---|---|
| Plain `60235673` | 16,708 (0.009) | |
| A | 16,668 (0.009) | 16,596 (0.009) |
| B | 16,559 (0.008) | 16,534 (0.010) |

Conclusion for A: recycling is stable (unlike diffusion it does not degrade with passes), and
the first pass adds +0.001 cosine, then nothing. That is within noise of plain, and IDs do not
move (A and B are 40-170 peptides below plain, also within run-to-run noise). The model has
nothing to correct on its own output with these features, which matches the lost-peptide
attribution (docs/directions/README.md): the 16k vs 40k gap is a per-candidate presence /
data problem, not an iteration problem. B's value can only be as an uncertainty signal; see
the chains evaluation (`60926609`).

### B chains result (2026-12-25)

`60926609`: B checkpoint, K = 8 chains, S = 4 passes. Deconvolution took 12,923 s (3.6 h) for
260,464 candidates, about 20x the deterministic eval. Sage then crashed on a script bug
(`--write-pin` takes no argument; fixed in 4738f9bb), so the search and analysis were rerun on the
saved outputs as CPU job `61404862`.

- Discovery: 16,527 peptides at 1% q (entrapment 0.009), the same as every other joint arm.
- The chains barely disagree. `agreement` is effectively binary (191,563 candidates at 0 and
  68,745 at 1, only 156 in between), and `spectrum_cv` has median 0 and 90th percentile 0.078.
  With these features, the noise the model was trained with does not change what it assigns.
- B1 (filter, `scripts/b_uncertainty_eval.py`): no gain anywhere on the grid. Requiring
  agreement >= 0.5 drops about 3,000 peptides (16,530 -> 13,550) for 0.0093 -> 0.0089 entrapment.
  CV thresholds remove almost nothing until 0.25, and then lose peptides.
- B2 (3-fold LDA rescoring): with Sage features only, 16,669 (0.0096); adding spectrum_cv and
  agreement, 16,696 (0.0099). +27 peptides (+0.16%) at slightly higher entrapment, well below the
  2% bar set in docs/directions/eval-data.md.

Conclusion for B: in this form, chain uncertainty carries almost no information beyond the
deterministic output and is ~20x slower. Together with A this closes the "iterate on the
share state" line. Next steps are the gated directions in docs/directions/README.md, starting
with the data/presence diagnostics.

## Diffusion v2: two designs that keep diffusion as the deconvolver (2026-12-25)

Why the v1 share diffusion was not a fair test of the idea: it diffused per-peak shares with the
whole window visible, under a deterministic blend toward uniform that never hid the answer (D1:
the model reads it back, 0.98-0.99), and per-peak shares given the window are close to unimodal,
so the best possible sampler equals the one-shot mean (D2, A, B all confirm). Both designs below
change *what* is diffused so that noise really removes information and the target has more
than one plausible answer.

### Design 1: masked discrete diffusion over candidate presence (MDLM-style)

- State: per candidate `z_k` in {present, absent, MASK}. Embedded (zero-initialised, like the
  recycle inputs, so a warm start from plain is exactly plain) and added to the candidate tokens.
  Committed-absent candidates are also removed from the share softmax (`cand_mask`), so their
  fragments must go to someone else or to "unexplained".
- Training: t ~ U(0,1); each candidate is masked with probability t, the rest show their true
  presence (absorbing-state forward process; MDLM, Sahoo et al. 2024). Loss = presence BCE on
  masked candidates only, weighted 1/t, plus the usual share loss with committed-absent
  candidates masked. Masked candidates carry no information, so there is no copy channel.
- Sampling: all masked; S steps; at each step predict presence for masked candidates, commit
  the most confident fraction (cosine schedule), sampled not thresholded; then one share pass on
  the final set. K chains give K candidate sets, i.e. set-level uncertainty.
- Reuse: presence head and `joint_loss` (src/joint.rs), schedule and unmasking code from
  `src/denovo/diffusion.rs` (`collate_random_timesteps`, `collate_all_masked`).
- Evaluation: sweep S in {1, 2, 4, 8} (S = 1 is one-shot presence) on the sweep set and 8 Th
  Sage: peptides at 1% q with entrapment, plus the attribution rates (empty vs over-full
  pseudo-spectra, scripts/lost_peptides.py), plus best-of-K vs mean over chains.
  Kill if S = 8 does not beat S = 1 on peptides at equal entrapment.
- Risk: it acts on the empty half of the losses (35%, candidates wrongly dropped) more directly
  than on the over-full half (58%); removing absent candidates can push more fragments onto the
  remaining ones. The attribution rates will show which way it moves.
- Cost: 1-epoch fine-tune from `59546507` like plain (~17-27 h A100) plus evals.

### Design 2: Gaussian diffusion over clean per-candidate sources with mixture consistency

- State: per-candidate clean intensity stacks `x_k[n, c] = ln(1 + I[n, c]) * share_k[n, c]`
  (`[B, N, T, K]`), noised as `x_t = x_0 + sigma * eps`, sigma log-uniform up to well above the
  data scale (EDM, Karras et al. 2022), so at sigma_max nothing of the answer remains.
- Denoiser: the existing `core` with the noised sources as an extra per-(track, candidate) input
  and a sigma embedding; it predicts x_0. The output head stays the K+1 softmax, and
  x_0_hat = observation x share, which *is* the projection onto {x >= 0, sum_k x_k + u = y}
  (multi-source diffusion with a Dirac mixture likelihood, Mariani et al. 2023; null-space
  projection, DDNM, Wang et al. 2022). The observation enters as a hard constraint at every
  step, not as a copyable state.
- Sampling: DDIM / Euler from sigma_max with the projected x_0_hat at each step, 1 vs 8 vs 32
  steps; K samples.
- Evaluation as design 1, plus the ambiguous subset (tracks whose true share is 0.2-0.8).
  Kill if 32 steps <= 1 step on that subset and on peptides.
- Risk: the conditional network still sees y and may ignore x_t (the A/B failure in a new
  form). Check the gradient norm through the x_t input during training; if it collapses, the
  fallback is an unconditional per-candidate source prior with posterior sampling.
- Cost: implementation larger than design 1; same fine-tune budget.

Order: design 1 first (cheaper, aimed at the measured presence failure), then design 2.

Revised order (2026-12-25, after discussion): design 2 first. Design 1 needs a candidate list up
front and decides presence only, which targets a symptom (the empty half of the losses), not
how fragments group with precursors. Design 2 diffuses the grouping itself.

### Design 2 as implemented (`--source-diffusion`, src/joint.rs)

Constraints from the discussion: the model must learn grouping rules, not peptides.
- Identity-free: a candidate is only its MS1 trace (isotope XIC), m/z, charge, apex and
  position in the window; discovery candidates carry no sequence or library hint (the hint
  inputs are zero). Train with no `--library` so no hint path exists at all.
- Candidate-order equivariant: no positional encoding over candidates or tracks; every design 2
  feature is per candidate. Test `candidate_order_does_not_matter` checks plain and design 2.
- Explicit leftover: the diffused stack has K + 1 sources, the last one "unexplained" (sources
  without a candidate), so signal of a missing precursor need not be pushed onto a wrong one.

State and forward process: `w = ln(1 + I) / max_window ln(1 + I)` (sources in [0, 1]),
`x_0 = w * s` with s the true per-candidate shares (a source's share split equally among its
present candidates; the split inside one source is not graded), `x = x_0 + sigma * eps`,
`ln sigma ~ U(ln 0.05, ln 20)`. At sigma 20 the per-track evidence is < 0.1 nats, i.e. the
answer is gone.

Denoiser (x_0-prediction, output = the K + 1 softmax, so `x0_hat = w * shares` is non-negative
and sums to the observation: the mixture projection is exact at every step):
- logits += `(1 + g0(sigma)) * w x / sigma^2` (the exact per-cell Bayes update for a one-hot
  share under Gaussian noise) `+ g1(sigma) * ln(clamp(x / w))` (lets genuinely shared fragments
  stay split at small sigma, where the one-hot evidence would harden them). g is a zero-init MLP
  of ln sigma.
- per-track posterior `q` under that evidence alone: added to the track-candidate attention
  bias (zero-init weight), and summarised per candidate (XIC cosine of the claimed signal to the
  candidate's MS1 XIC, claimed intensity fraction) and per track (unexplained and best
  posterior) into the tokens (zero-init linears), plus a sigma embedding. This is the channel
  through which the sampler conditions on a partial grouping hypothesis.
- Loss: the usual source-level share cross-entropy plus presence BCE.

Sampling: Karras rho = 7 schedule from 20 to 0.05; DDIM at `--eta 0`, ancestral at 1; one step
equals one denoise of pure noise (the one-shot model), `steps = 0` the deterministic x = 0 pass.
Chains (`--samples`) are independent samples for uncertainty.

Diagnostics: each epoch logs the learned weights (evidence and log-share gates at sigma
min/max, attention weight, token-linear norms; if the gates and norms stay near zero the network
ignores x beyond the fixed evidence, the risk noted above), share MAE over all labelled cells
and over ambiguous cells (true share 0.2-0.8) for 1 and N steps. `--sweep-teacher` takes
sigmas for design 2. sweep.tsv gains `share_mae` and `share_mae_amb` columns.

Planned run (needs go-ahead): 1-epoch fine-tune from `runs/train_joint_59546507/best.safetensors`
(batch 16, lr 3e-4, mix-prob 0.5, 2-day limit), then sweep 1/8/32 steps (eta 0 and 1), and
8 Th discovery against plain / A / B on peptides at 1% q with entrapment.

Submitted 2026-12-25 from pinned `experiments/994cbbd6` (build `61573092`); training `61573093`
failed in 2.5 min (CUDA matmul on a non-contiguous stacked feature tensor, CPU tests do not
catch it), dependents cancelled. Resubmitted from pinned `experiments/6bf3516c` (build
`61576946`) by `scripts/codon_submit_source.sh`:

| Job | What |
|---|---|
| 61576947 | design 2 fine-tune, 1 epoch from `59546507`, no library |
| 61576948 | sweep 1/8/32 steps, eta 0, teacher sigmas 0.05/0.2/1/5/20 |
| 61576949 | sweep 1/8/32 steps, eta 1 |
| 61576950 / 61576951 | 8 Th discovery at 1 / 8 steps (eta 0) |

Start check (61576947): 0.48 steps/s, ~18 h for the 30,416-step epoch. Warm-start validation:
1 step 0.5702 per-window cosine, equal to the plain base (0.5703, the zero-init design 2
variables leave it unchanged); 8 steps 0.4534 before training (the sampler with untrained
x-features). The plain fine-tune reached 0.766 after the same epoch.

Epoch 1 (61576947, 17h50m), full 64-batch validation, per-window cosine:

| | 1 step | 8 steps (eta 0) | plain fine-tune `60235673` |
|---|---|---|---|
| per-window cosine | 0.7389 | 0.6231 | 0.7657 |
| share MAE, all labelled cells | 0.1167 | 0.1254 | |
| share MAE, ambiguous cells (0.2-0.8) | 0.2790 | 0.4162 | |

Learned weights: evidence gate 0.08 at sigma_min / 0.81 at sigma_max, log-share gate 1.14 / -0.01,
attention weight 0.91, token-linear norms 5.6 (track) and 3.6 (cand). So the network does use
the noisy sources (the risk that it would ignore x_t did not happen), and at small sigma it
swapped the one-hot evidence for the log-share copy, as intended for shared fragments. But the
sampler hurts: 8 steps lose 0.116 cosine against 1 step, and most on the ambiguous cells.
1 step is also 0.027 below the plain fine-tune (training spends part of the epoch on low-noise
copying). Sweeps (1/8/32, eta 0 and 1, teacher sigmas) and discovery pending.

Sweeps on the 2,482-window sweep set (61576948 eta 0, 61576949 eta 1; plain 0.7881, A 0.7886,
B 0.7880 on the same set):

| steps | cosine eta 0 | cosine eta 1 | share MAE (eta 0) | ambiguous MAE (eta 0) |
|---|---|---|---|---|
| 1 | 0.7659 | 0.7659 | 0.1104 | 0.2636 |
| 8 | 0.6509 | 0.6529 | 0.1212 | 0.4196 |
| 32 | 0.6219 | 0.6234 | 0.1275 | 0.4497 |

Teacher (true sources noised at sigma): 0.975 / 0.890 / 0.773 / 0.769 / 0.766 at sigma
0.05 / 0.2 / 1 / 5 / 20. The denoiser only gains from x below sigma ~ 1.

Reading: more steps are monotonically worse on every per-window metric, with eta barely
mattering, and worst on the ambiguous cells. That is partly by construction (one posterior
sample is further from the truth than the posterior mean, and 1 step is roughly that mean), but
the ambiguous-cell MAE was the metric meant to favour the sampler and it went the wrong way:
the sampler hardens shared fragments onto one precursor. The kill criterion (32 steps <= 1 step
on the ambiguous subset) is met. Discovery (1 vs 8 steps, 61576950/51) decides whether the
harder assignments help identification anyway.

Discovery, PXD046285 8 Th, peptides at 1% q (entrapment share in brackets):

| Model | pseudo (model) | model only | direct + model |
|---|---|---|---|
| plain fine-tune `60235673` | 16,708 | | |
| A, 0 passes `60926601` | 16,668 (0.009) | 1,466 | 34,735 |
| design 2, 1 step | 16,069 (0.008) | 1,322 | 34,591 |
| design 2, 8 steps | 11,753 (0.010) | 693 | 33,962 |

Conclusion: design 2 fails. 8 sampler steps lose 27% of the peptides against 1 step, and the
hardened assignments do not help identification. 1 step is 4% below plain.

Across v1 share diffusion, A, B and design 2, every iterative or stochastic sampler conditioned
on the full window has matched or lost to the one-shot model. With the window visible, the
posterior over shares is effectively unimodal, so a sampler can only add variance to the mean.
The larger, unexplained gap is 16-17k (every joint model) vs 40k (the earlier single-query
model) and 33k (direct Sage), together with the checkpoint curve (held-out peptides fall as
narrow-window cosine rises), which points at the training target, not the sampler.

## Diffusion v3: a window-blind source prior (2026-12-26)

Why: in v1, A, B and design 2 the network saw the whole window, so the best it can do is the
posterior mean, which a one-shot pass already gives; sampling only added variance. Here the
denoiser never sees the window intensities. It models what one precursor's clean fragment stack
looks like, and the window enters only through the mixture projection at every sampler step
(multi-source diffusion with a mixture constraint, as in audio source separation). Iteration is
then the only way prior and observation meet, so steps are needed by construction.

- Prior (src/source_prior.rs): per candidate k, EDM denoiser `D(x_k, sigma | c_k)` over its
  stack `x_k` `[N, T]` (`w * share`, as in design 2). Inputs: the noisy stack, cosine of each
  track to k's own MS1 isotope trace, track m/z and m/z relative to the precursor, k's MS1
  trace, m/z, charge, apex and position, and sigma. Not the window intensities (test
  `prior_diffusion_projection_sampler_and_window_blindness` scales the window and checks the
  prior's output is unchanged). Only the track list (which m/z had signal) is shared with the
  window. Per-track MLP plus pooled mixing over k's own tracks, so candidates are processed
  independently (order-equivariant, no peptide identity).
- Training: EDM loss, `ln sigma` half from N(-1.2, 1.2^2), half from U(ln 0.05, ln 20) (so the sampler's high-sigma steps are trained), clamped to [0.05, 20], sigma_data 0.25, from
  scratch, targets as design 2 (absent candidates 0).
- Sampling: Karras schedule; at each step every candidate's estimate is projected onto the
  window (shares = estimate ratios, plus `beta * w` "unexplained", beta 0.1), then a DDIM /
  ancestral update from the projected stacks. One step = prior means projected, i.e. an
  MS1-trace apportionment baseline.

Realistic expectations. Without peptide identity, what the prior can know about one precursor's
fragments is mostly elution (fragments co-elute with its MS1 trace with a similar shape) and weak
mass relations, which the conditional model also sees. Posterior sampling with a learned prior
usually trails a well-trained conditional model on in-distribution data. The case for it is
generalisation: it cannot fit window-level statistics of merged narrow windows, which the
checkpoint curve suggests the joint models do, and it is structurally closer to the earlier
single-query model (40k peptides). Decision rule: worth pursuing only if 8 or 32 steps beat
1 step clearly and the peptides approach or beat plain (16.7k); below the raw window (8.6k)
it is dead.

Runs: the first submission (`7adf7ab3`, train `61906347`) ran out of memory on an 80 GB A100
before its first step. The prior's activations are `[batch, candidates, tracks, width]`, i.e.
16 x 64 x 2048 x 128 floats (1 GB) per tensor and dozens per step at 4 layers. Its dependents
were cancelled. Resubmitted at `a964da9a` with `--prior-dim 64 --prior-layers 3` (about a
quarter of the memory): build `61907845`, train `61907846` (2 epochs from scratch), sweeps
`61907847` (eta 0, teacher sigmas) and `61907848` (eta 1), discovery `61907849` (8 steps) and
`61907850` (32 steps), separation audit `61907858` (below) on both.

Epoch 1 (30,416 steps, 21.2 h, 0.40 steps/s, ~10 GB): train loss 0.024, validation per-window
cosine 0.371 at 1 step and 0.324 at 8 steps (raw window 0.369; plain joint ~0.77 on the same
metric family). Per-candidate cosine 0.225 (raw 0.359). Intensity fraction present 0.014 /
absent 0.017, presence 0.015 / 0.017: the prior does not even tell absent candidates (eluting
> 120 s away) from present ones. So one step is about the raw window and 8 steps are below it,
which fails the decision rule above. Training was cancelled after epoch 1 to free the GPU (about
20 A100-hours). The `afterany` sweeps, discovery evals and audit then ran on the epoch-1
checkpoint for the final numbers. The checkpoint can be resumed with `--init` if wanted.

Sweep set (2,482 windows, raw 0.379, plain 0.788), epoch-1 checkpoint:

| steps | 1 | 8 | 32 |
|---|---|---|---|
| eta 0 (`61907847`) | 0.380 | 0.331 | 0.309 |
| eta 1 (`61907848`) | 0.380 | 0.338 | 0.307 |

Teacher (true stacks noised at sigma, one denoise + projection): 0.965 at sigma 0.05, 0.639 at
0.2, 0.407 at 1, 0.382 at 5, 0.380 at 20. Once the noise reaches the data scale (sigma_data
0.25), the prior adds almost nothing over the raw window. The 0.965 at sigma 0.05 is copying the
almost-clean input, not knowledge. So the window-blind prior has learned essentially no grouping
information, and the sampler makes things worse with every step, as in designs 1 and 2. Ambiguous-cell
share MAE is flat (0.388 -> 0.381).

Held-out 8 Th discovery, 8 steps (`61907849`): **2,472 peptides** at 1% q (entrapment 0.010),
against raw window 8,611 and plain 16,708. Separation audit (`62391215`, same reference set as
below): median purity enrichment over raw **0.82x** (plain 1.93x, design 2 at 8 steps 1.9x),
recall 0.23, purity 0.012. Design 3 at 8 steps is less pure than the raw window. The 32-step
eval and the combined audit were cancelled (32 steps scored lower than 8 on the sweep, 0.309
vs 0.331).

Verdict: design 3 is dead by its own decision rule (below the raw window). It confirms the
conclusion of the audit below. No sampler, conditional (designs 1-2) or prior-based (design 3),
separates better than the information in its denoiser. A window-blind, identity-free prior
knows almost nothing about which fragments belong to a precursor: MS1 co-elution is not enough
on its own. The information has to come from the window itself (as in plain and single-query),
from fragment-level priors (predicted spectra, which the identity-free constraint rules out), or
from better training data for the conditional model.

## Why diffusion does not help: separation audit on real 8 Th data (2026-12-26)

Question: is the problem that the pseudo-spectra are not separated well enough for Sage?
`scripts/separation_audit.py` (CPU job `61906499`, output `analysis/sepaudit.tsv` on Codon)
needs no labels. Reference: the union over runs of rank-1 target PSMs at 1% q (52,396
precursors, one peptide each, lowest q wins). For every run, the pseudo-spectrum of each
reference precursor is matched to that peptide's b/y ions (20 ppm, as Sage is configured):
- recall: the fraction of the peptide's ions present in the raw window that the pseudo-spectrum keeps;
- purity (explained): the fraction of pseudo-spectrum intensity on the peptide's ions;
- enrichment: purity divided by the raw window's purity for the same precursor (1 means no separation).

| run | found | empty | median peaks | recall | purity | enrichment vs raw (p25-p75) |
|---|---|---|---|---|---|---|
| raw window | 12,330 | 0% | 2,048 | 1.00 | 0.017 | 1 |
| single-query `56576931` | 47,211 | 1% | 122 | 0.67 | 0.245 | 12.4 (6.0-23.5) |
| plain joint `60235673` | 19,486 | 25% | 1,190 | 0.88 | 0.020 | 1.9 (1.2-3.0) |
| design 2, 1 step | 18,731 | 24% | 1,204 | 0.88 | 0.019 | 1.85 (1.2-2.8) |
| design 2, 8 steps | 13,115 | 31% | 563 | 0.44 | 0.015 | 1.9 (1.1-3.0) |
| v1 cold diffusion, 8 steps | 11,168 | 57% | 0 | 0.00 | 0.000 | 2.1 (1.0-3.8) |

(found: precursors whose reference peptide Sage reports at 1% q. Recall and enrichment
medians are over non-empty spectra in the last column.)

Sage outcome is predicted by purity, given recall. Pooled over runs, with recall >= 0.75
the ID rate is 0.24 at purity < 0.05, 0.84 at 0.05-0.10, 0.94 at 0.10-0.20 and 0.98 above.
Recall matters as a second factor: with purity 0.10-0.20 the rate is 0.12 / 0.80 / 0.91 / 0.94
across recall quartiles.

Findings:
1. Yes, it is separation, and specifically purity. The joint models barely separate: their
   pseudo-spectra are ~2x purer than the raw window, against 12x for the single-query model, and
   most of their non-empty spectra sit in the purity < 0.05 bin, where Sage finds a third of
   them. The 16.7k vs 40k gap is this gap. The reference is biased toward the single-query
   model (it supplies 47k of the 52k precursors), but the joint models' enrichment is just as
   low on precursors the plain model itself identifies (2.5x vs 9.8x) or the raw window
   identifies (2.3x vs 5.4x).
2. The joint model's failure mode is "keep or drop the whole window". It keeps 94% of the ions
   (median recall) and almost all interference, or it returns an empty spectrum (25%). It does
   not cut the window down to one precursor's fragments.
3. Diffusion sampling thins the spectrum *at random* with respect to the true peptide. Paired
   design 2, 1 -> 8 steps (34,294 precursors non-empty in both): 48% of peaks kept, 71% of the
   peptide's matched ions kept, purity x1.04. A sampler that separated better would raise
   purity. This one drops peaks nearly regardless of which precursor they belong to, so it
   loses recall without gaining purity, and Sage loses 30% of the IDs. v1 cold diffusion is
   the same thing, taken further.
4. So more sampler steps cannot help as long as the denoiser's sense of which fragments belong
   to a precursor is this weak. Sampling commits to choices, and when the choices are no better
   than chance, committing only removes signal. The one-shot mean keeps every fragment a
   little, which is the best Sage can do with an uninformative assignment.

Implication: the work is in the assignment signal (what the model knows about which fragments
belong to which precursor on *real* wide windows), not in the sampler. The single-query model
gets 12x enrichment from the same window. Its differences from the joint models are the target
(library-narrowed peptide targets), the data (overlay on wide stores instead of merged narrow
windows), and the per-query architecture. The checkpoint curve (held-out IDs fall while narrow
validation rises) points at the data. Design 3 is a fair test of the same point: its prior never
sees the window, so it cannot learn merged-window shortcuts. Its audit row shows whether it
separates, independent of the ID count.

## Next route: gate 1 (co-eluting candidates over-claiming fragments), 2026-12-27

Proposed next diffusion direction: start from the single-query model (12x purity) and use
diffusion to make the candidates of a window consistent with each other. The single-query model
scores each candidate independently with sigmoid shares, so co-eluting candidates can each claim
the same fragment intensity. Gate 1 checks whether that happens and whether it costs IDs.
`scripts/overclaim.py` (CPU `62397223`): for each candidate it sums the shares that
co-eluting candidates of the same window put on its peaks (weighted by RT overlap), then writes
a post-hoc mixture-consistent MGF (each peak divided by max(1, summed claim)), which Sage then
searches (`62397224`, `runs/search_sq_projected`).

- Over-claiming is common: 84 co-eluting neighbours per candidate (median). A median 27% (mean
  38%) of a pseudo-spectrum's intensity sits on peaks claimed > 1.2x in total. Projection would
  remove a median 10% (mean 19%) of each spectrum's intensity.
- It barely costs IDs. The Sage ID rate is about 0.21 in every over-claim bin, except the top bin
  (>= 75% of intensity over-claimed: 0.18). That bin's entrapment share is 1.4% against 0.6-0.8%
  elsewhere, so heavy over-claiming mainly adds false hits. 4,142 of 47,684 PSMs at 1% q share
  their peptide with another candidate of the same window.
- Post-hoc projection: **40,529 peptides at 1% q (entrapment 0.010)** against 40,390 (1.0%) as
  is. +0.3%, i.e. noise.

So "make the candidates agree" has little headroom on peptide counts. A learned joint version
could move intensity rather than only rescale it, but the gate does not justify a diffusion model
built for it. The more relevant difference is in the training targets (src/library.rs
`peptide_target`, train.rs). The single-query model was trained to output only the tracks that
co-elute (cosine >= 0.8) with the peptide's fragment XIC. The joint models are trained to output
the whole narrow source window, which also holds other co-isolated ions and background (the code
notes a peptide's top fragments are ~8% of a narrow window's intensity). A perfect joint model
would therefore still emit impure pseudo-spectra. That fits its 2x purity better than the
architecture or the sampler does. A library-free version of the same narrowing keeps the
identity-free constraint on targets as well as inputs: own = tracks of the source window whose
XIC co-elutes with the candidate's MS1 isotope trace.

## Target-purity gate (2026-12-28): the joint target is ~1% peptide

`scripts/target_purity.py` (CPU `62415026`/`62415027`) measures, for 3,000 identified queries
per store on two narrow stores (Astral 2 Th `ci_astral_2th_mixed` run 01, QE-HFX `pxd013658`),
the purity of three target definitions against the peptide's own b/y ions (20 ppm; purity =
b/y-matched intensity / kept intensity; recall = kept b/y intensity / all b/y intensity in the
window; b/y-only, so purities are lower bounds, but comparable across definitions):

| target | Astral 2 Th purity (recall) | QE-HFX purity (recall) |
|---|---|---|
| whole narrow window (joint models' target) | **0.011** (1.0) | **0.010** (1.0) |
| MS1-co-elution narrowed, cos >= 0.6 | 0.032 (0.29) | 0.058 (0.45) |
| MS1-co-elution narrowed, cos >= 0.8 | 0.000 (0.00) | 0.071 (0.17) |
| peptide-narrowed, cos >= 0.6 | 0.121 (0.82) | 0.048 (0.84) |
| peptide-narrowed, cos >= 0.8 (single-query recipe) | **0.290** (0.64) | 0.128 (0.62) |

Findings:
1. The joint models' training target is ~99% not the peptide, even in a 2 Th window. A perfect
   model of that target emits ~1%-pure pseudo-spectra; the measured 2x enrichment on 8 Th data
   is close to what that target allows (2 Th -> 8 Th is ~4x more ions, and the model keeps the
   window). This, not the architecture or sampler, caps the joint models.
2. The library-free narrowing (co-elution with the candidate's MS1 isotope XIC) fails its gate:
   it loses most of the peptide's fragments (recall 0.17-0.45 at useful thresholds, 0 on the
   Astral store at 0.8) while gaining little purity. The MS1 trace is too coarse a reference,
   and co-eluting neighbours pass it: this is also why design 3 learned nothing.
3. The peptide-narrowed target (the `--peptide-target 0.8` recipe of the 40k single-query model)
   is ~26x purer than the whole window at 0.64 recall. Identity is used only to build the
   training target; the model input stays identity-free, like the single-query model itself.

Conclusion: fix the target, with peptide narrowing. Next experiment: per-candidate
peptide-narrowed shares in `train-joint` (own = own-window tracks co-eluting, cos >= 0.8, with
the summed XIC of the candidate's b/y-matched tracks; needs no predicted library, only the
query peptidoforms already in the corpus), everything else as the plain joint model; judge on
held-out 8 Th peptides at 1% q and the separation audit. Diffusion is re-tested only after the
one-shot model trained on this target approaches single-query purity.

### Narrow-target fine-tune (pinned `587389fa`, swarm-implemented)

`narrow_shares` (src/joint.rs) narrows each labelled source to the union, over its candidates,
of own-window tracks that co-elute (cos >= `--narrow-target`) with the candidate's b/y-matched
reference XIC; >= 4 kept matched tracks required per candidate, else it narrows nothing.
Identity (the query peptidoform) builds the target only; model inputs are unchanged, as is
inference, and no model variables change. Harness `scripts/codon_submit_narrow.sh`.
Jobs: build `62418314`, train `62418315` (1 epoch from `59546507` best, `--narrow-target 0.8
--mix-prob 0.5 --lr 3e-4`), discovery eval `62418316` (1 step), separation audit `62418317`
(vs raw / single-query / plain). Control: plain fine-tune `60235673` (16,708 peptides,
1.93x purity enrichment). Success: purity enrichment moves toward the single-query 12x and
peptides clearly exceed 16.7k at <= 1% entrapment.

Epoch-1 validation (narrowed targets, so not comparable with earlier cosines): val loss
0.540 -> 0.234; per-window cosine to the narrowed source 0.199 -> **0.290** (raw window 0.097,
i.e. 3.0x raw); per-candidate 0.251 -> 0.277 (raw 0.153); intensity fraction given to present
candidates 0.0185 -> 0.0150 (the model keeps less of the window, as intended), absent 0.005 ->
0.007. The model learns the purer target; whether that becomes purer pseudo-spectra and more IDs
on real 8 Th data is the eval (`62418316`) and audit (`62420161`).

**Result (eval `62418316`, audit `62420161`): the target was the bottleneck.**

| model | peptides at 1% q (entrapment) | purity enrichment vs raw, median (p25-p75) | empty | median peaks |
|---|---|---|---|---|
| raw window | 8,611 (1.2%) | 1 | 0% | 2,048 |
| plain fine-tune `60235673` | 16,708 (0.9%) | 1.9x (1.2-3.0) | 25% | 1,124 |
| **narrow-target fine-tune `62418315`** | **30,406 (0.9%)** | **6.4x (2.9-12.8)** | 5% | 224 |
| single-query `56576931` | 40,390 (1.0%) | 12.2x (5.9-23.3) | 1% | 121 |

One epoch on the narrowed target, same architecture, same inputs, same inference: +82%
peptides over the matched plain fine-tune at equal entrapment, 3.3x purer pseudo-spectra, and
the all-or-nothing failure mode is gone (empty 25% -> 5%, median recall 0.75). Direct Sage plus
this model: 40,085 peptides (6,816 model-only at 3.4% entrapment). It closes ~60% of the gap
to the single-query model, and was still improving at the end of the epoch.

Next, in order: (1) train longer and from scratch on the narrowed target (and add wide-window
overlay data, the single-query model's other ingredient); (2) only then re-test diffusion
(design 2's source-space sampler retrained on narrowed targets): with a denoiser that now
separates (6.4x), the sampler finally has real signal to commit to, so 1 vs 8 steps is a fair
test for the first time.

## Round 2 (2026-12-29): longer + real wide windows, diffusion re-test, recipe ablation

Review note on the 30k run: `narrow_shares` keeps only the b/y-matched tracks that co-elute
(not every co-eluting track as `peptide_target` does), and the zeroed intensity is left
unlabelled (grouped_share_loss gives it neither a source nor "unassigned"). The single-query
recipe keeps every co-eluting track and labels the rest explicitly not-own. Both are tested.

Three chains (`scripts/codon_submit_round2.sh`), implemented by gpt-5.6-luna swarm workers:
- A: from scratch, 4 x 20k steps, narrowed target, plus real wide-window stores
  (`--wide-joint --wide-frac 0.5`: real acquired windows, one source per identified candidate
  holding its narrowed tracks; held-out PXD046285 stays excluded by pretrain_args.py).
- B: design 2 source-space diffusion fine-tuned from the narrow model (`62418315`) on narrowed
  targets; sweeps at 1/8/32 steps (eta 0 with teacher sigmas, eta 1) and 8 Th discovery at 1
  and 8 steps. First fair diffusion test: the denoiser now separates (6.4x).
- C: single-query recipe ported (`--narrow-all --narrow-unassigned`), otherwise matched to
  `62418315`.

Round 2 jobs. B (diffusion) and C (recipe ablation), pinned `f204900c`: build `62885033`;
B train `62885035`, sweeps `62885036` (eta 0) / `62885037` (eta 1), evals `62885038` (1 step)
/ `62885039` (8 steps), audit `62885040`; C train `62885041`, eval `62885042`, audit `62885043`.
A (from scratch + wide windows), pinned `88c0b933` after a positive-path `joint_wide` test
(two real peptidoforms, shared-ion 0.5/0.5 split, background unlabelled): build `62885485`,
train `62885486`, eval `62885487`, audit `62885488`.
Start-up checks: A loads 54 stores (12 narrow, 42 wide; 486,647 narrow and 549,569 wide train
anchors; validation narrow-only), 80,000 steps at 0.65 steps/s (~34 h). C's unassigned
background holds 70.6% of validation intensity (the share narrowing removes, now labelled not-own).

### Round 2 results for B and C (2026-12-30); A still training

8 Th PXD046285 discovery, unique peptides at 1% q (entrapment share in brackets). The audit
columns are medians over the 55.8k reference precursors from `logs/sepaudit.62885040.out` and
`.62885043.out`. "explained" is the b/y share of the pseudo-spectrum's intensity (raw 0.017).

| run | pseudo peptides | direct + model | explained | recall | peaks | empty |
|---|---|---|---|---|---|---|
| raw window | 8,611 (1.2%) | | 0.017 | 1.00 | 2048 | 0 |
| plain joint `60235673` | 16,708 (0.9%) | 34,752 | 0.018 | 0.86 | 1065 | 26% |
| narrow `62418315` | 30,406 (0.9%) | 40,085 | 0.118 | 0.75 | 222 | 5% |
| B diffusion, 1 step | 33,074 (0.9%) | 41,723 | 0.139 | 0.73 | 179 | 3% |
| B diffusion, 8 steps | 19,645 (1.0%) | 36,070 | 0.106 | 0.30 | 48 | 14% |
| C single-query recipe | 33,433 (1.1%) | 41,739 | 0.187 | 0.60 | 102 | 7% |
| single query (reference) | 40,390 | | 0.233 | 0.64 | 120 | 1% |

B, the diffusion re-test: diffusion sampling still hurts. 8 steps lose 41% of peptides against
1 step at the same entrapment. Recall falls from 0.73 to 0.30, so the sampler again drops true
peaks and does not purify (explained 0.139 to 0.106). The validation sweeps agree: source cosine
is 0.324 at 1 step, 0.294 at 8 and 0.279 at 32 with eta 0, and 0.300 and 0.285 with eta 1.
The teacher sweep explains why. With the clean target noised only to sigma 0.05 the denoiser
reaches 0.342, against 0.324 from pure noise. So it barely uses x_t: the conditioning carries
almost all of the information, and iterating only adds error. B's 1-step gain over narrow
(+8.8%) is confounded. It is one more epoch on the same target with noise-augmented input, so
it is not evidence for diffusion. Verdict: separating well (6.4x) did not make iterative
sampling useful.

C, the recipe ablation (same init and epoch count as narrow `62418315`): +10% peptides
(33,433 against 30,406), and purity rises to 11x raw against 6.9x. Entrapment is 1.1%, a little
above 0.9%. Labelling the unassigned background as not-own works. C closes most of the purity
gap to single query (0.187 against 0.233) but still trails it on peptides by 17%. Its higher
empty rate (7%) and lower recall (0.60) point at over-suppression on hard precursors.

### Round 2 result for A (2026-12-30): from scratch with real wide windows

Train `62885486` (80k steps, 33.8 h), eval `62885487`, audit `62885488` (57.5k reference
precursors; the medians for the reference runs move by at most 0.01 against the B/C audits).
Validation source cosine was 0.218, 0.228, 0.247 and 0.249 at 20k, 40k, 60k and 80k, still
rising slowly at the end.

| run | pseudo peptides | direct + model | explained | recall | peaks | empty |
|---|---|---|---|---|---|---|
| narrow `62418315` | 30,406 (0.9%) | 40,085 | 0.111 | 0.74 | 218 | 6% |
| A wide from scratch | 34,467 (1.0%) | 42,668 | 0.117 | 0.73 | 205 | 3% |

A is the best joint model so far: +13% over narrow and +3% over C. Combined with the direct
search it gives 42,668, the highest of any run. The gain is coverage, not purity: purity is
unchanged (7.3x raw) while 15% more precursors are identified (41,634 against 36,117 PSMs found)
and fewer spectra are empty. Caveat: A changes two things at once, the wide-window data and
much longer training from scratch (80k steps against one 30k-step fine-tune), so the cause is
not isolated. C's recipe raised purity and A's raised coverage, so the obvious next run combines
them: A's setup with `--narrow-all --narrow-unassigned`.

### Round 3 chain D (2026-12-30): A's setup with C's recipe

Wide samples now honour `--narrow-unassigned` (`1fcf855c`): intensity that no kept source claims
goes to one extra unowned source, as on narrow samples. Before this fix a combined run would have
applied C's recipe to the narrow half only. Chain D is A (from scratch, 4 x 20k steps, wide
windows) plus `--narrow-all --narrow-unassigned`, pinned `1fcf855c`: build `63383311`, train
`63383312`, eval `63383313`, audit `63383314` (compares raw, sq, plain, narrow, A and D).
Question: does C's purity gain (11x against 6.9x) stack with A's coverage gain (+15% found)?

### Round 3 chain D result (2027-01-01)

Train `63383312` (80k steps), eval `63383313`, audit `63383314` (58.8k reference precursors).
Validation source cosine was 0.390, 0.417, 0.442 and 0.451 at 20k, 40k, 60k and 80k (C's target
scale, raw 0.171).

| run | pseudo peptides | direct + model | PSMs | explained | recall | peaks | empty |
|---|---|---|---|---|---|---|---|
| narrow `62418315` | 30,406 (0.9%) | 40,085 | 36,542 | 0.108 | 0.73 | 218 | 6% |
| C sq recipe | 33,433 (1.1%) | 41,739 | 39,382 | 0.187* | 0.60* | 102* | 7%* |
| A wide scratch | 34,467 (1.0%) | 42,668 | 42,100 | 0.114 | 0.73 | 205 | 3% |
| D wide + sq recipe | 35,401 (0.9%) | 43,313 | 41,532 | 0.159 | 0.60 | 105 | 10% |
| single query | 40,390 | | 47,684 | 0.223 | 0.63 | 118 | 2% |

(*from the C audit, whose reference set differs slightly; medians move by at most 0.01.)

D is the best joint model: 35,401 peptides at 0.9% entrapment (+2.7% over A, +5.9% over C,
+16% over narrow), and 43,313 with the direct search, the highest of any run. The two gains only
partly stack. Purity rises from A's 7.1x raw to 10x, but PSMs stay flat (41,532 against 42,100)
because more spectra come out empty (10% against 3%). Lost precursors show it: their median
recall is 0.06 in D against 0.50 in A. The unassigned label teaches the model to drop everything
on hard precursors instead of returning a noisy spectrum. D still trails single query by 12%
on peptides. Candidate next step (no new training): fall back to A's spectrum where D's is
empty, or search both and take the union at matched FDR.

## Is diffusion used wrongly? Two CPU checks before any new diffusion run (2027-01-01)

Why diffusion lost so far: the search engine rewards the posterior mean. Splitting an ambiguous
fragment 0.5/0.5 keeps the true peak, while a sampler commits and drops it about half the time,
which is why recall fell from 0.73 to 0.30 with more steps in chain B. Designs 1, 2 and B also
saw the whole window, so the noisy state carried almost nothing (B teacher: 0.324 to 0.342).
Design 3 is the textbook inverse-problem use, a window-blind prior plus an exact mixture
constraint. But it was trained on 2026-12-26, on the old ~1%-pure targets, for one epoch at
reduced size, so its failure was not conclusive. Two cheap checks decide whether it deserves a
proper rerun. (The loader narrows targets for every model type, so `--prior-diffusion
--narrow-target 0.8` would already train the prior on pure targets, with no code change.)

### Check 1: headroom on D (`scripts/headroom.py`, jobs `63882672`, `63883348`)

8 Th PXD046285, same Sage config as the evals, unique peptides at 1% q:

| variant | peptides | entrapment |
|---|---|---|
| D | 35,401 | 0.9% |
| fallback: D's empty spectra replaced by A's (97,000 replaced) | 35,549 | 0.9% |
| concat: D and A spectra in one search | 35,186 | 1.4% |
| oracle restore: D plus the window's true b/y peaks it dropped, on lost reference precursors (240,152 peaks) | 44,157 | 2.0% |

- D misses 17,309 of its reference precursors (6,003 with an empty spectrum, 11,306 non-empty).
  For 99.9% of them the raw window still holds at least 4 matched b/y ions. The information is
  in the window, and D suppresses it.
- Identity-free combining of D and A gives nothing (+0.4% fallback, concat worse).
- The oracle is an upper bound and leaks: it restores the ions of the union reference, which
  holds the 1%-FDR false hits of six runs, so entrapment doubles. Counting targets only
  (peptides minus entrapment), it gains 8,173 (+23%). The real ceiling for "restore suppressed
  true peaks" lies between that and zero, likely near the upper end, since most of the reference
  comes from single query at 1% FDR.

### Check 2: can a window-blind prior know which tracks are own? (`scripts/prior_signal.py`)

Narrow stores (Astral 2 Th, 212 queries; QE-HFX, 155), tracks as in `target_purity.py`, label =
in the peptide-narrowed target (uses identity only for labels), identity-free per-track features
(MS1 cosine, apex offset, width ratio, consensus cosine, m/z features, intensity and rank,
amino-acid ladder counts, b/y complement pairs), 5-fold CV grouped by query. Own tracks are 2.8%
and 3.5% of all tracks.

| store | model | PR AUC | precision at recall 0.3 / 0.5 / 0.7 |
|---|---|---|---|
| Astral | MS1 cosine only | 0.208 | 0.28 / 0.18 / 0.08 |
| Astral | logistic, all features | 0.171 | 0.26 / 0.18 / 0.09 |
| QE-HFX | MS1 cosine only | 0.274 | 0.42 / 0.32 / 0.13 |
| QE-HFX | logistic, all features | 0.262 | 0.42 / 0.33 / 0.15 |

Ladder and complement features add nothing, and the logistic model does not beat MS1 cosine
alone. The numpy tree model scored far below both (PR AUC 0.05 to 0.06), so it is broken, not
informative. Caveats: per-track models only, a set-level prior could exploit more; small query
samples.

### Verdict

The headroom is real, up to about +23% peptides, and it sits in recall: D drops true window peaks
on hard precursors. But the only identity-free signal for which tracks belong to a precursor is
MS1 co-elution, at low precision, and the conditional model already sees it. A window-blind prior
retrained on pure targets would therefore restore peaks by co-elution alone, bringing back wrong
peaks with the right ones. So a design 3 rerun has low expected value, and it is not recommended
as the next GPU spend. The headroom points at D's recall instead: its unassigned label
over-suppresses. Cheaper fixes to test first: post-hoc share tempering or a share floor on D's
outputs (CPU), then a down-weighted unassigned loss (GPU).

### Follow-up: lower share cutoff on D (CPU, jobs `63883554`, `63883555`, 1.2 h each)

`deconvolve-joint --min-share` (default 0.05) drops peaks below that share. 44% of D's
candidate spectra are empty although their median presence is 0.75, so the cutoff was the
obvious identity-free version of the oracle restore.

| min share | peptides | entrapment |
|---|---|---|
| 0.05 (D) | 35,401 | 0.9% |
| 0.02 | 35,839 | 0.9% |
| 0.01 | 34,611 | 1.1% |

0.02 gains 1.2%, and 0.01 loses peptides and raises entrapment. So the cutoff is not what hides
the oracle's headroom. The true peaks D drops mostly get shares near zero, below the wrong peaks
that come back first. Recovering them needs a better ranking inside the model, not a looser
output threshold. 0.02 is a small free gain for D's default.

### Round 4 chain E (2027-01-01): unassigned-loss weight sweep on D

`--unassigned-weight w` scales the share-loss term on intensity with no candidate (the
unassigned label) during training only; validation keeps weight 1, so losses stay comparable
(test in `joint_pair_labels_and_learns`). Hypothesis: D's unassigned label teaches it to
empty hard precursors (10% empty spectra, median recall 0.06 on lost precursors), and a lower
weight restores true peaks at some purity cost. Three 20k-step fine-tunes of D with identical
settings, with weight 1 as the matched control for the extra training. Pinned `144a03b2`:
build `63893744`; w=1 train `63893745` eval `63893746`; w=0.3 train `63893747` eval
`63893748`; w=0.1 train `63893749` eval `63893750`; audit `63893751` (sepaudit_E, vs D).
Decision rule: a weight below 1 must beat the control on peptides at <= 1% entrapment.

### Chain E result (2027-01-01)

8 Th discovery at 1% q; the audit is `logs/sepaudit.63893751.out` (58.8k reference precursors).

| run | peptides | direct + model | PSMs found | explained | recall | peaks | empty |
|---|---|---|---|---|---|---|---|
| D | 35,401 (0.9%) | 43,313 | 41,247 | 0.158 | 0.60 | 104 | 10.2% |
| w=1 control (+20k steps) | 35,819 (0.9%) | 43,534 | 41,776 | 0.157 | 0.62 | 109 | 9.6% |
| w=0.3 | 36,038 (0.9%) | 43,655 | 43,305 | 0.134 | 0.70 | 166 | 5.1% |
| w=0.1 | 35,195 (1.0%) | 43,158 | 43,097 | 0.116 | 0.75 | 220 | 3.3% |

The weight does what it was meant to. At 0.3, empty spectra halve, recall rises from 0.62 to
0.70 and precursor IDs rise 3.7% over the control. Median recall on lost precursors rises from
0.10 to 0.38. But peptides gain only 0.6% over the control (219) at the same entrapment. At 0.1
the purity loss wins and peptides fall below the control. So 0.3 passes the decision rule,
narrowly. Most of the extra precursors are peptides already found through another precursor
(charge state or window), so the recovered recall barely becomes new peptides. The extra 20k
steps alone gave +1.2% (the control over D). w=0.3 (`63893747`) is now the best joint model,
36,038 peptides and 43,655 with the direct search, still 11% below single query (40,390).
Neither recall tuning nor the share cutoff closes the gap. The oracle headroom (+23% targets)
needs true peaks ranked above wrong ones, which the current model cannot do.

## Multiple-hypothesis diffusion test (2027-01-01)

The one use of sampling the search engine might reward: draw several separations per candidate
and let Sage pick whichever identifies, instead of averaging them. `deconvolve-joint
--emit-chains` writes every chain as its own spectrum (id `<precursor>#s<j>`), and `--eta`
overrides the design-2 sampler's stochasticity. Model B (`62885035`, design 2, narrowed
targets), K = 4 chains at 8 steps, eta 0 (chains differ only by their start noise) and eta 1.
Per eta: (a) the 4 chains searched alone, (b) the 4 chains plus B's 1-step spectra in one Sage
search (`scripts/codon_concat_search.sbatch`, FDR controlled jointly). Baselines: B 1-step 33,074
and B 8-step 19,645 peptides. Pass: (b) beats 33,074 at <= 1% entrapment. Caveat from the
headroom check: more spectra per candidate means more decoy chances (D+A concat rose to 1.4%).
Pinned `2983f025`: build `64099495`; eta 0 samples `64099496`, plus 1-step `64099497`; eta 1
samples `64099498`, plus 1-step `64099499` (`scripts/codon_submit_multihyp.sh`).

**Eta 0 result: fails.** The 4 chains alone gave 26,154 peptides at 2.0% entrapment (8-step
single sample: 19,645 at 1.0%). The 4 chains plus B 1-step gave 31,364 at 2.2%, below B 1-step
alone (33,074 at 0.9%), so the samples cost IDs and double the false-match rate. The chains do
differ: each identifies about 21.6k PSMs, and of 29,307 identified precursors 14,929 are found
by all 4 chains and 6,300 by only one (205 where chains disagree on the peptide). But the
diversity is which true peaks each chain happens to keep, not alternative separations that
reach precursors the mean misses. Each extra spectrum is another decoy chance, which tightens
the FDR cutoff more than the union adds. Sampling took 4 h 39 min on an A100 (about 70 min
per chain).

**Eta 1 result: fails, slightly worse than eta 0.** The 4 chains alone gave 24,992 peptides at
2.3% entrapment, and with B 1-step 31,222 at 2.2% (eta 0: 26,154 and 31,364). Per-chain PSMs fell
to about 20.7k. Of 27,791 identified precursors, 14,537 are found by all 4 chains, 5,658 by only
one, and 253 have chains that disagree on the peptide. More sampler noise adds no useful
alternative separations, only more dropped peaks. Sampling took 4 h 53 min.

**Verdict.** Letting Sage pick among sampled hypotheses does not rescue diffusion. Both etas lose
to the 1-step posterior mean (33,074 at 0.9%) and double the entrapment rate. Together with the
round-2 results this closes the multiple-hypothesis route for design 2: sampled chains are noisy
copies of the mean, not distinct explanations of the window.
