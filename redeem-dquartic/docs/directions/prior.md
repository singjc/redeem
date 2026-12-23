# Directions: priors and changing what is diffused

Lane: diffusion for DIA deconvolution driven by priors, or by diffusing a different object than
the per-(track, cycle) share state. A (recycling) and B (noised recycling chains) are baselines only.

## 1. Where the posterior is actually multimodal

Diffusion beats regression only when p(answer | window) has several separated modes; otherwise the
posterior mean (what the plain model learns, and what cosine rewards) is optimal. D1/D2 fit that:
the share state is near-deterministic given the window, so the trajectory adds nothing.

| Object | Multimodal? | Why |
|---|---|---|
| Share of one peak given the full window | Rarely | Softmax per (n, c) already encodes ambiguity as a split. A 50/50 split is a ridge, not two modes. |
| Shared fragment m/z of co-eluting precursors with similar XICs | Non-identifiable, not multimodal | Any split fits the data equally. Samples spread along a flat ridge; the mean is the honest answer. |
| **Which candidates are present** (set of K) | **Yes** | "A present and B absent" vs "B present and A absent" explain the same peaks. Discrete, combinatorial, coupled across all tracks. |
| **Missing candidate** (true precursor not in the list) | **Yes** | Signal goes either to `unassigned` or gets stolen by a wrong candidate. Two distinct explanations. |
| Per-candidate fragment spectrum given its sequence | Mostly unimodal | Foundation-model prediction is sharp. Useful as a prior, not as a sampling target. |
| Elution profile shape | Mostly unimodal | Peak shape is smooth; MS1 XIC pins it. Multimodal only for split/tailing peaks. |

Conclusion: real multimodality is **set-level and discrete** (presence, missing candidates), not in
continuous shares. Also, the discovery gap (16k vs 33k direct, 40k single-query) is more plausibly a
candidate-set and export problem than a cosine problem, so directions that touch the set are the
ones that can move identifications.

## 2. Directions (ranked)

### Rank 1: Set-level masked discrete diffusion over candidate presence (MDLM style)

What: absorbing-state discrete diffusion. MDLM reduces the absorbing-state D3PM loss to a mixture of
masked-LM losses and samples by progressively unmasking ([Sahoo et al. 2024, arXiv:2406.07524](https://arxiv.org/abs/2406.07524)).
Here the "tokens" are the K candidate presence bits (present / absent / masked), optionally plus
"slot for an unlisted precursor".

Why: this is the only object with genuine multiple modes (Section 1). Unmasking one candidate at a
time lets later decisions condition on earlier ones ("A explains these fragments, so B is absent"),
which a factorised presence head cannot do. Leakage of the D1 kind is avoided because masked
tokens carry no information and unmasked tokens are the model's own committed samples, exactly as
in MDLM ancestral sampling. Multiple samples give a set-level uncertainty for FDR.

Maps to code: `JointModel` already has a per-candidate presence head (`train_loss`, presence_weight).
Add a per-candidate 3-way input embedding (present / absent / mask) added to the candidate
tokens, mask ratio t ~ U(0,1) at training, loss = presence BCE on masked candidates plus
`joint_loss` with shares restricted to unmasked-present + masked candidates. Inference: unmask top-
confidence candidates in S steps, then one plain share pass. `src/denovo/diffusion.rs` already has an
x0-parameterised multinomial masked scaffold (`collate_random_timesteps`, `collate_all_masked`) to
borrow schedule and sampling code from.

Cheapest decisive experiment (no training first): **oracle presence**. Run the plain checkpoint
`60235673` with candidates filtered to the true present set (labels exist in `JointBatch`) on the
20-batch sweep set and on held-out PXD046285 8 Th Sage. If oracle presence lifts per-window cosine
well above 0.788 and peptides at 1% q by thousands, the set is the bottleneck and this direction is
worth a 1-epoch fine-tune (~27 h A100, same as self-cond). If oracle presence barely helps, drop it.
Cost of the oracle: under 1 GPU-hour.

Risks: presence labels are noisy (absent = "moved away from elution"); set errors may already be
small; K is small so the combinatorics may be easy enough for one shot.

### Rank 2: Foundation/library prior with the window as likelihood (source-space posterior sampling)

What: change the diffused object from shares to **per-candidate sources** x_k(fragment, cycle) =
spectrum_k x elution_k, with the observed window y = sum_k x_k + background + noise. Diffusion
posterior sampling combines the prior score with a measurement-residual gradient using a Tweedie
estimate of the clean state ([Chung et al. 2023, DPS, arXiv:2209.14687](https://arxiv.org/abs/2209.14687)).
Audio has the same structure: Multi-Source Diffusion Models learn a joint prior over sources and
separate by conditioning on the mixture ([Mariani et al., arXiv:2302.02257](https://arxiv.org/abs/2302.02257)),
and unsupervised separation with diffusion source priors does it per source ([arXiv:2512.07226](https://arxiv.org/abs/2512.07226)).

Why: this is the original idea of "diffusion for deconvolution" done properly: the prior lives in a
place where it has real content (fragment intensity pattern from redeem-foundation, peak shape),
and the likelihood (sum must equal observed) is exact and known. Nothing is leaked; the model never
sees the answer. It also degrades gracefully for candidates without a confident prediction.

Maps to code: `library.rs` already provides predicted spectra per precursor and `matched()` per
track (the "hint"); `deconvolve_joint.rs` tiles and exports shares; shares follow as
x_k / sum_j x_j. A first version needs no learned diffusion prior at all: treat the hint as a
Gaussian/Dirichlet prior on spectrum_k and the MS1 XIC as prior on elution_k, and solve the
likelihood by projected gradient (NMF with priors). Only if that helps, train a small diffusion
prior over (spectrum, XIC) pairs from library + narrow-window identifications.

Cheapest decisive experiment: **prior-only deconvolution** on the 20-batch sweep set: shares
from hint_k x MS1-XIC_k, refined by 50 projected-gradient steps on the sum constraint, CPU or one
GPU-hour. Compare per-window cosine with raw 0.3785 and plain 0.7881, and as a feature: does adding
it to the plain model's logits beat plain? If prior-only reaches > 0.7 the prior carries most of the
signal and DPS-style sampling is justified; if < 0.5 the foundation prior is too weak here.

Risks: hint coverage (library dropout/decoy hints in `assign_hints`), fragment m/z collisions,
background not modelled, DPS step-size tuning, cost per window of gradient through the prior.

### Rank 3: XIC peak-shape prior (diffusion over elution profiles)

What: same source-space formulation, but the prior is only over the elution profile (a 1-D
diffusion or flow model over T-cycle XIC shapes, trained on clean narrow-window XICs).

Why: co-eluting precursors are separated in time by a few cycles; a sharp shape prior can split
shoulders that MS1 alone cannot (weak MS1, chimeric MS1 features).

Maps to code: `extract.rs` / `window.rs` already produce XICs; train on clean anchor XICs from
`joint_pair` narrow sources.

Cheapest experiment: residual audit on the plain model: bin windows by apex separation of the top
two candidates and by MS1 XIC cosine to reconstruction. If error concentrates where apexes differ
by 1-3 cycles and MS1 is weak, the shape prior has room; otherwise skip. One CPU-hour.

Risks: the plain model already sees the MS1 XIC, so gains may be small; peak shapes vary with
gradient and instrument.

### Rank 4: Discrete diffusion over per-peak assignments (D3PM)

What: categorical diffusion over the assignment of each (track, cycle) to one of K+1 classes.

Why it ranks low: per-peak assignment given the set is not multimodal (Section 1), and the softmax
already represents the split. Hard categorical samples of a genuinely split peak are worse than the
soft share. Worth doing only as a coupled component of Rank 1 (assignment conditioned on a sampled
set), not alone. Decisive check: the same oracle-presence run; if residual errors given the true
set are small, per-peak diffusion has nothing to fix.

### Rank 5: Conditional flow matching / consistency models

What: regress a velocity field along fixed conditional paths, giving straighter trajectories and
fewer steps than score diffusion ([Lipman et al. 2023, arXiv:2210.02747](https://arxiv.org/abs/2210.02747)).

Why it ranks last: it changes the sampler, not the information. On a unimodal share posterior a
flow collapses to the regression answer, and the measured result (1 step >= N steps) will repeat.
Useful only as the cheap sampler inside Rank 1 (discrete flow matching) or Rank 2, or to make B's
chains cheaper (K x S passes).

## 3. Recommended order

1. Oracle-presence run of plain `60235673` (sweep set + Sage). Gate for Rank 1 and 4.
2. Prior-only source-space deconvolution (hint x MS1 XIC + sum constraint). Gate for Rank 2.
3. Residual audit by apex separation. Gate for Rank 3.
4. Then one 1-epoch fine-tune of the winner against plain and A/B, judged on peptides at 1% q at
   equal entrapment, not mean cosine (cosine rewards the posterior mean and cannot show the value
   of sampling).
