# Diffusion directions beyond A/B: synthesis (2026-12-23)

Three read-only memos, written by Claude Fable 5.1 workers, each from a different angle:
[separation.md](separation.md) (diffusion as source separation / inverse problem),
[prior.md](prior.md) (priors, and changing what is diffused), [eval-data.md](eval-data.md)
(metrics, ground truth, objectives). Caveat: web search was unavailable to the workers, so
citations are from memory. Check them before quoting (in particular arXiv:2512.07226 in
prior.md). The numbers quoted from DESIGN.md were spot-checked and match.

## Where the three memos agree

1. **Per-window cosine cannot show a sampler's value.** It is maximised by the posterior mean,
   which is what the one-shot model already outputs. Any diffusion arm must be judged on
   peptides at 1% q with entrapment, on an *ambiguous subset* (tracks with true share 0.2-0.8,
   or shared fragments of co-eluting candidates), and on distribution scores (energy score,
   calibration, best-of-K minus mean).
2. **Diffusion only beats one-shot prediction where the posterior has more than one mode, or
   when each step adds a constraint or information.** Per-peak shares given the window are
   close to unimodal (a 50/50 split is a ridge, not two modes). Genuine multimodality is at the
   *set* level: which candidates are present, and whether the true precursor is missing from
   the list.
3. **The 16k vs 40k discovery gap is upstream of the sampler.** Every joint arm lands at
   15-17k. Longer training raised narrow-window cosine but cut held-out peptides
   (25,475 -> ~17k). Merged narrow windows are a valid additive target but not a valid
   distributional one (each source keeps its own scan timing and noise floor), and 55% of
   pseudo-spectra are empty.

## Cheap gates first (no training, ~6 A100-h total)

| Gate | What | Decides |
|---|---|---|
| G1 gap diagnosis | Classifier AUC telling merged 8 Th blocks from real 8 Th windows; which of the 40k single-query peptides the joint model loses (empty vs thin spectra, crowded windows); Sage on the 3k-step / 1-epoch / 2-epoch plain checkpoints | Whether everything else waits for a data fix (re-binned merges, library-simulated DIA, PXD046283/046285 narrow-vs-wide truth) |
| G2 oracle presence | Plain `60235673` with candidates restricted to the truly present set, on the sweep set and 8 Th Sage | Whether the candidate set is the bottleneck (gate for set-level diffusion) |
| G3 prior-only deconvolution | Shares from library hint x MS1 XIC, refined by projected gradient on "sources sum to the window" | Whether a spectrum/elution prior carries enough signal to justify posterior sampling |
| G4 sampler-aware B eval | When `60926609` lands: energy score, calibration on ambiguous tracks, best-of-K minus mean, B2 with a random-column control, against a 4-seed plain ensemble | Whether B's samples carry more than ensemble-level information |

## Diffusion directions, ranked (each gated)

1. **Multi-source diffusion in source space with hard mixture consistency** (MSDM-style joint
   prior over per-candidate clean XIC stacks; DDNM-style projection onto "sum = observation"
   every step). Both separation.md (#1) and prior.md (#2) land here independently. It is the
   most faithful version of "diffusion for DIA deconvolution". Noise destroys a *source*, the
   observation enters as a constraint rather than a copyable state, and the projection onto
   {x >= 0, sum = y} is exactly the existing K+1 softmax, so the `core` network and output head
   are reusable. ~1 A100-day. Kill if 32 steps <= 1 step on the ambiguous subset and IDs.
2. **Set-level masked discrete diffusion over candidate presence** (MDLM-style unmasking of
   present/absent, optionally a slot for an unlisted precursor). It targets the only genuinely
   multimodal object, and the masked scaffold in `src/denovo/diffusion.rs` is reusable. Only
   if G2 shows oracle presence adds thousands of peptides.
3. **Clean-source prior plus posterior sampling** (BASIS/DPS/Pi-GDM). The prior trains on
   unpaired confident single-precursor stacks and predicted spectra x MS1 shapes, so it
   sidesteps the merged-window shift. Toy first (~0.5 A100-day). Only if G3 reaches cosine
   > 0.7.
4. **Interference inside the trajectory** (eval-data.md #4): the forward process adds
   `joint_mix` donors with a growing alpha(t), so the network *input* changes per step, unlike
   the current cold diffusion where only the share state changed. A cheap variant of the
   existing code.
5. **Turning samples into IDs**: K-chain Sage search with K-matched decoy competition, or MBR
   selection over chains. Inference only, on B's chains. Only if best-of-K minus mean > 0.01.

Dropped or demoted: per-peak categorical (D3PM) diffusion (not multimodal given the set);
flow matching / consistency models alone (they change the sampler, not the information; keep
them only as fast samplers inside 1-3 or to distil B); Dirichlet/simplex share diffusion
(only as an ablation of B).

## First result: lost-peptide attribution (G1, CPU only, 2026-12-24)

`scripts/lost_peptides.py` on the single-query model (`56576931`, search
`search_discovery_pxd046285_w8_nolibneg_long_feat_pseudo`) vs plain joint `60235673`
(`search_joint_60235673_steps_1`), same 260,464 candidate precursors, peptides at 1% q:

| | Single-query | Joint |
|---|---|---|
| Peptides at 1% q | 40,390 | 16,708 |
| Shared | 16,162 | 16,162 |
| Empty pseudo-spectra | 11.4% | 55.9% |
| Median peaks per pseudo-spectrum | 66 | 0 |

The joint model's peptides are almost a subset of the single-query ones (546 joint-only). For
the 24,228 it loses, the joint pseudo-spectrum of the same precursor is:

- empty in 8,487 (35%): the fragments went to other candidates or to "unexplained";
- 20+ peaks in 14,149 (58%), with a median of **250 peaks vs 103** in the single-query
  spectrum: the joint model kept *too much*, i.e. a chimeric spectrum that no longer scores.

So the joint model fails in both directions per candidate (all or nothing), not only by
winner-take-all. That points at per-candidate presence/assignment calibration, which supports
G2 and the set-level direction (2), and argues against blaming the sampler. A confound to keep
in mind: `56576931` was trained with library-narrowed peptide targets and overlay on wide
stores (DESIGN.md experiment 1 note), so its labels and data differ, not only the architecture.

Still open in G1: the merged-vs-real artefact probe. The checkpoint curve already exists in
DESIGN.md ("Long plain baseline"): held-out 8 Th peptides fall monotonically with training,
25,475 (3k steps) -> 17,367 (2 epochs, `59546507`) -> 16,708 (+1 epoch fine-tune, `60235673`),
while narrow-window cosine rises 0.430 -> 0.591. That is the overfitting signature the
eval-data memo asked for, so no new job is needed for it.

G2 is implemented and ready to run (`train-joint --epochs 0 --init <ckpt> --sweep-oracle`,
writes oracle.tsv; `evaluate_joint_oracle` in src/joint.rs). One short GPU job on the sweep set.

## Recommended order

1. G1 now, while A/B train (analysis and inference only).
2. G2 and G3 (each under ~1 GPU-hour).
3. G4 when `60926609` finishes.
4. Then at most one 1-epoch fine-tune of the winning direction (1 if G1 is clean, else after
   the data fix), judged against plain, A and B on peptides at 1% q at equal entrapment.

## Outcome of A and B (2026-12-25)

A (recycling) is stable but flat: +0.001 cosine, IDs unchanged. B (noised chains): chains
almost never disagree, B1 filtering only loses peptides, and B2 rescoring adds 27 peptides
(+0.16%). See DESIGN.md "A/B results" and "B chains result". G4 is therefore answered
negatively for this B, which moves G1-G3 (data, presence, prior) to the front.
