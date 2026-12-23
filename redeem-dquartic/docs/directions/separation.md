# Direction memo: diffusion as source separation / inverse problem

Lane: keep the original dquartic idea (diffusion deconvolves DIA windows) but fix the reason it
lost. Baselines: plain one-shot `60235673` (per-window cosine 0.788 on the 2,482-window sweep
set, ~16.7k peptides at 1% q on PXD046285 8 Th), A (recycling) and B (noised recycle chains),
both training now.

Citation note: web search was unavailable in this session; references are from memory with
arXiv ids and should be spot-checked before they go in a paper.

## Why the share-space cold diffusion could not win (constraint for every option below)

1. The state `a[n,c,k]` was built from labels and fed into logits: the network learns to copy
   (D1: 0.98-0.99 at t <= 0.5). Any direction that conditions on a label-derived state repeats this.
2. The observation is fully present at every step, so the posterior p(shares | window) is the only
   thing to learn. A one-shot net trained with cross-entropy already outputs its mean. Iteration
   only helps if (a) the posterior is multimodal and we score samples rather than the mean, or
   (b) each step adds a constraint the one-shot net cannot express (e.g. a learned prior over
   *clean sources* evaluated jointly), or (c) the prior is trained on more data than the
   conditional (unpaired clean data).
3. Per-window cosine to soft targets favours the mean. Decisive metrics must be identification
   counts at fixed entrapment, or cosine on the ambiguous subset (shared fragments of co-eluting
   candidates, max true share < 0.7).

Point (c) is the strongest argument for the separation framing: a prior over **clean
single-precursor XIC stacks** can be trained on every confident narrow-window ID (and on
predicted spectra x MS1 XIC shapes), without needing mixtures at all, which also sidesteps the
merged-window distribution shift that likely caps discovery at ~16k.

## Directions, ranked

### 1. Multi-source diffusion with hard mixture consistency (MSDM + DDNM-style projection)

What: learn a joint score over K clean sources `x_k[n,c] >= 0` (per-candidate fragment XIC
stacks on the window's track grid) and sample them conditioned on `sum_k x_k + u = y`
(observation, u = unexplained). MSDM (Mariani et al., "Multi-Source Diffusion Models for
Simultaneous Music Generation and Separation", arXiv 2302.02257) does exactly this for audio
stems, with a Dirac-likelihood sampler that keeps the sum exact. The hard constraint is a linear
projection per value, the same as DDNM's range/null-space split (Wang et al., arXiv 2212.00490)
and the "mixture consistency" layer of Wisdom et al. (ICASSP 2019). In dquartic, the projection
onto `{x >= 0, sum = y}` is literally a softmax over K+1, i.e. shares: diffuse in intensity space,
project to shares every step.

Why it might win: the denoiser is a model of what one peptide's XIC stack looks like (co-elution
of its fragments, shape matching its MS1 isotopes, hint spectrum when present), trained at all
noise levels on Gaussian-noised clean sources, so nothing leaks: noise genuinely destroys
information and the target is x0 of a *source*, not the answer to the mixture. Steps add
information because each step re-applies the consistency constraint against an updated estimate
of the competitors.
Why not: if the one-shot conditional net already captures this structure, the prior adds nothing,
and K up to ~30 sources x N tracks x T cycles is a big generative state. Gains concentrate on
the ambiguous subset.

Mapping: `JointBatch` gives everything (`ms2 [B,N,T]`, candidate tokens, MS1 XICs via the isotope
helper, hint `[B,N,K]`). Reuse `core` as the per-source denoiser with a new input
`x_t[B,N,T,K]` (log1p intensity, not shares) and sigma embedding (the recycle `noise` embedding
slot). Output head stays `log_shares [B,N,T,K+1]`; x0_k = y * share_k, so the consistency
projection is built in. Training data: `joint_pair` on narrow windows gives exact per-source
x0 = I * shares; `joint_mix` donors become extra "sources" or the u term. Sampler replaces
`infer` (Euler-Maruyama or DDIM, 16-32 steps).

Cheapest decisive experiment: warm start from `60235673`, train 1 epoch on the same donor-mixed
data with sigma ~ log-uniform on x (EDM schedule), denoiser input = noised clean sources plus the
observation. Evaluate on the sweep set: 1 step (= projected x0 from pure noise, should match
plain) vs 32 steps, both cosine on all windows and on the ambiguous subset, then 8 Th Sage.
Cost: ~same as the plain fine-tune (one epoch, ~1 A100-day incl. eval). Pass: ambiguous-subset
cosine +0.02 and peptides at 1% q up at equal entrapment. Kill if 32 steps <= 1 step.

Risks: the conditional version still sees y and can ignore x_t (the A/B finding in a new form).
Mitigate by checking that the x_t pathway has non-trivial gradient norm and by the variant
below (2), which removes y from the network entirely.

### 2. Unconditional clean-source prior + posterior sampling (BASIS / DPS / Pi-GDM)

What: train p(x) over a *single* candidate's clean XIC stack (given its candidate token only),
never seeing a mixture; separate at inference with Langevin/annealed posterior sampling on
`y = sum_k x_k + u` (Jayaram and Thickstun, BASIS, arXiv 2002.07942), with DPS gradients
(Chung et al., arXiv 2209.14687) or the pseudo-inverse guidance of Pi-GDM (Song et al., ICLR
2023). DDRM (Kawar et al., arXiv 2201.11793) applies when the operator is linear with known SVD,
as here (the sum operator has a trivial SVD).
Why it might win: the prior can train on every confident ID from many runs and on synthetic
stacks (predicted spectrum x MS1 XIC shape), decoupling it from the merged-narrow-window mixtures
that hurt discovery. It is the cleanest test of "does diffusion add something".
Why not: posterior sampling with 10-30 sources is slow (100+ steps x K evaluations) and
notoriously sensitive to the guidance scale; the factorised prior ignores competition, which the
one-shot net handles well. Also u (background, unlisted precursors) needs its own prior or a
sparsity penalty.
Mapping: reuse candidate tokenisation and the track encoder from `core`, single-candidate batches
(K = 1). The sum likelihood is a 5-line function on `[B,N,T,K]`.
Experiment: toy first, 2-3 sources from `joint_pair` narrow windows, sum-of-sources oracle
mixtures, compare to the one-shot model on the same blocks. Cost: ~0.5 A100-day. Kill if it
does not beat the plain model on the ambiguous subset of the toy.

### 3. Proper simplex diffusion on shares (Dirichlet / logit-Gaussian, x0-prediction)

What: if diffusion stays in share space, use a forward process that destroys information and a
state that is never label-copyable at t near 1: Dirichlet diffusion (Avdeyev et al., arXiv
2305.10699), Dirichlet flow matching (Stark et al., arXiv 2402.05841), or Gaussian noise on
logits with x0-prediction and SNR-weighted loss. Key change vs the current cold diffusion: the
loss weight must emphasise high noise, and the sampler must use the predicted x0 to recompute
the posterior q(x_{t-1} | x_t, x0), not a deterministic interpolation.
Why it might (not) win: this fixes exposure bias, but diagnosis point 2 still holds: the
conditioning window carries all the information, so the best it can do is match the one-shot
mean, plus calibrated samples. That overlaps B almost entirely.
Mapping: `forward_t`, `corrupt`, `interpolate` replaced; head unchanged.
Experiment: only as an ablation of B (same chains, Dirichlet noise instead of logit Gaussian on
the model's own output). Cost ~0.5 A100-day. Rank low.

### 4. Generative data-space diffusion of the clean window (original framing, Option A sampler)

Predict the clean source window from the mixed window with x0-prediction and real noise. As a
conditional model of x0 given y, this is the one-shot model with extra steps; it only becomes
useful with the multi-source joint state of direction 1. Fold into 1, do not run separately.

## What training target makes multi-step sampling strictly useful

- Target is x0 of each **source**, under noise that destroys x0 (Gaussian in log1p intensity,
  sigma up to >> data scale), and the state is never derived from labels at inference-relevant
  noise levels. Loss weighted toward high sigma (EDM weighting).
- The observation enters as a **constraint/projection**, not only as conditioning, so each step
  adds information the previous step lacked (direction 1), or not at all (direction 2).
- The prior is trained on data the conditional cannot use (unpaired clean single-precursor
  stacks).
- Judge by samples: identifications at fixed entrapment and ambiguity-subset cosine, with
  sample variance as a rescoring feature (shared with B2).

## Recommendation

Run 1 (MSDM-style, hard consistency) next, after A/B report; if the conditional variant
collapses to ignoring x_t, run the toy of 2 before investing more. Treat 3 as a B ablation and
drop 4. Independently of the sampler, add the ambiguous-subset metric to `evaluate_joint`; without
it no diffusion arm can show its expected gain.
