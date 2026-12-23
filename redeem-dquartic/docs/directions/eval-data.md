# When can diffusion show value in dquartic? Evaluation, ground truth, objectives

Lane memo (2026-12-23). Read-only review of DESIGN.md (results, Rethink, D1/D2), DATASETS.md,
`src/joint.rs` (`evaluate_joint_with`, `train_loss`), `src/joint_mix.rs`, `src/window.rs`,
`scripts/compare_discovery.py`, `scripts/b_uncertainty_eval.py`.
Citations are from memory. Live web search was not available in this session, so check them
before quoting them externally.

## Bottom line

Diffusion cannot win under the current setup. Three things all point against it:
(i) the metric (`cosine_src`, cosine to a soft source-share target) is maximised by the posterior
mean, (ii) the target (merged 2 Th windows) contains a shortcut that the one-shot model already
overfits (longer training: narrow cosine 0.52 -> 0.59, held-out peptides 25k -> 17k), and
(iii) the objective leaks the answer through the state (D1: 0.98-0.99 teacher-forced).
Fix (ii) first. The 16k vs 40k gap comes from the data, and no sampler work can be judged until
the plain model gets back near the single-query model's 40k.

## Ranked recommendations

### 1. Diagnose the 16k vs 40k gap on the data side (highest priority)

Rationale. The narrow-window metric went up while discovery went down, and every joint arm
(plain, self-cond, diffusion) lands at 15-17k with entrapment 0.009. So the cause is shared
upstream of the sampler. `window::pair` sums real narrow acquisitions, so each source keeps its
own scan timing, noise floor and AGC pattern. A real 8 Th window has none of these. 55% of
pseudo-spectra are empty, which is the signature of confident winner-take-all assignment that
leans on those cues. Contributing factors to separate:
(a) the merge artefact; (b) joint competition (K candidates) against the single-query
formulation; (c) the candidate list and the min-share threshold (already ruled out); (d) Sage
settings on sparse spectra (fragment count and min-peaks filters drop empty or thin spectra).

Cheap experiments (all inference or analysis, no training, < 4 A100-h total):
- **Artefact probe.** Train a logistic or 1-layer classifier on per-window features (cycle-time
  jitter, per-track scan-timing variance, intensity quantiles) to tell merged 8 Th blocks
  (`pair --merge 4`) from real `pxd046285_8th` windows. AUC > 0.8 confirms a learnable
  shortcut. Cost: CPU minutes.
- **Overlap attribution.** Split the 40k single-query peptides into: found by joint, lost by
  joint. For the lost ones, record candidates per window, share of tracks given to another
  candidate, and empty or near-empty spectrum rate. If the lost ones are mostly empty spectra
  in crowded windows, cause (b) or (a) dominates. If they are thin but non-empty, it is (d).
  Cost: a pandas script on existing outputs.
- **Checkpoint curve on held-out wide data.** Run Sage on the 3k-step, 1-epoch and 2-epoch
  plain checkpoints (25k, ?, 17k). A monotone fall confirms overfitting to the narrow
  distribution. Cost: about 3 discovery evals.

Plan change. AUC high plus a monotone fall: stop sampler work and do recommendation 2 next.
If the lost peptides are concentrated in sparse spectra with AUC near 0.5: fix the output
side (soft shares, a `min_peaks` floor, Sage params) before anything else.

### 2. Make the ground truth match real wide windows

Merged narrow windows are a valid *additive* target, because ion counts add. They are not a
valid *distributional* target, because the inputs look different from deployment data.
Options, from cheapest to strongest:
- **Shared-grid re-binning.** Resample every source in a merged block onto one cycle grid,
  with matched centroiding and noise floor. Then run the probe from rec. 1 again and aim for
  AUC near 0.5.
- **Library-simulated DIA.** Put predicted spectra, RT and IM (redeem or Prosit-like) onto real
  empty-window backgrounds, so the per-candidate truth is exact at precursor level, not only
  source level. Synthetic DIA benchmarks of this kind (e.g. Synthedia; the LFQbench-style
  mixtures of Navarro et al. 2016) are standard for checking deconvolution claims.
- **Real paired acquisitions.** Same sample, narrow and wide runs: PXD046283/PXD046285
  (2 Th and 8 Th HEK, same study, already on disk). Peptide-level truth = narrow-run IDs.
  Evaluation is set-level recall/precision of wide-run pseudo-spectrum IDs against narrow IDs,
  not spectrum cosine.
- **Two/three-proteome mixtures** (ci_astral_2th_mixed, pb_d7 HYE). These give ratio truth: an
  ID is right if its A/B fold change matches the species ratio. Mis-assigned shared fragments
  distort ratios, which is exactly where a sampler should help.
- **Entrapment** (ProteoBench, `_p_target`) stays the arbiter of FDR, using the combined
  entrapment estimate (Wen et al. 2025, "Assessment of FDR control in proteomics using
  entrapment" style) rather than the raw share.

Experiment. Fine-tune plain from the 3k-step checkpoint for 0.3 epoch on re-binned merges,
early-stopping on held-out 8 Th peptides. About 8 A100-h. Plan change: if peptides go above 25k
and keep rising with steps, the data was the bottleneck. Retrain A/B on the fixed data before
judging them.

### 3. Evaluation that can reward a sampler

Cosine to the mean target is a proper score only for the mean. A sampler needs metrics that
reward distribution quality, computed on the same 2,482-window sweep set:
- **Energy score / CRPS** per window over K samples (Gneiting & Raftery 2007): ES =
  E||X - y|| - 0.5 E||X - X'||. A deterministic model gets no credit for spread. If B does not
  beat a "plain + Gaussian jitter of matched spread" baseline on ES, its samples carry no
  information.
- **Calibration.** Bin `ms2_share_sd` and check |error| against sd (a reliability diagram), and
  coverage of 80% chain intervals on the true share. Report it for ambiguous tracks (true share
  in 0.2-0.8) separately. On clean tracks every model is fine.
- **Best-of-K vs mean.** `max_k cosine(sample_k, y)` minus `cosine(mean, y)` measures
  multimodality. Close to 0 means the posterior is unimodal and sampling cannot help beyond a
  confidence feature.
- **Identification level.** Peptides at 1% q with entrapment, and the B2 rescoring delta from
  `b_uncertainty_eval.py`. Also: is the entrapment-vs-target AUC of `spectrum_cv` above 0.6?
  This is the only metric that ships to users. Rescoring gains with extra features follow the
  Percolator/MS2Rescore logic, so the control has to have the same feature count (add a random
  column).
- **Ensemble control.** Compare against 4 plain seeds (deep-ensemble variance,
  Lakshminarayanan et al. 2017). Diffusion uncertainty has to beat ensemble uncertainty to
  justify itself.

Cost: post-hoc over B chain outputs (job 60926609) plus one K = 8 pass on the sweep set. Under
2 A100-h. Plan change: ES and calibration no better than ensembles, and B2 gain under 2%, means
diffusion is used only as a cheap ensemble or dropped.

### 4. Objectives that make multi-step strictly useful

Iteration only helps if each step adds information or computation that one pass lacks:
- **Destroy information in the input, not only in the state.** The interference has to be in
  the trajectory. Forward process = add donor windows (`joint_mix`) with a growing `alpha(t)`,
  so the network input `x_t` changes per step. Cold diffusion (Bansal et al. 2022) works when
  the degradation is in the observed signal. In the current form only the scalar state changes.
- **Remove the copy channel.** Never build the state from the truth. Use self-generated states
  (self-conditioning, Chen et al. 2022 "Analog Bits") or recycling (AlphaFold2), which A/B
  already do. D1 shows this is mandatory.
- **x0 vs eps.** With bounded simplex shares, x0 (or v) prediction is right. Epsilon failed
  (division by alpha(1) = 0.1). Keep x0 with a schedule that has a high-noise end. If states
  are continuous logits, use EDM-style preconditioning (Karras et al. 2022).
- **Consistency training** (Song et al. 2023) forces one-step and multi-step to agree. It is
  useful for distilling B into one pass once B is shown to help, not before.
- **MBR decoding toward identification.** Rather than the chain mean, pick the sample (or the
  per-candidate spectrum) that maximises expected Sage-like score agreement with the other
  chains (minimum Bayes risk, Kumar & Byrne 2004). Or feed all K chain spectra to Sage and keep
  the best PSM with a K-corrected decoy competition (decoys get K tries too). This turns
  multimodality into IDs. Cost: inference only, K = 8 Sage searches (about 1 A100-h plus CPU).

Plan change: if best-of-K minus mean (rec. 3) is under 0.01, skip MBR. If K-chain search with
K-matched decoys raises peptides at equal entrapment, that is the first real diffusion win.

## Related prior work on DIA deconvolution (context)

DIA-Umpire (Tsou et al. 2015) builds pseudo-MS/MS from precursor-fragment elution correlation.
Specter (Peckner et al. 2018) does linear unmixing of DIA spectra against a library. Both are
judged by IDs at controlled FDR, not by spectrum fidelity. dquartic should be judged the same
way.

## Recommended order of the next 3 experiments

1. **Gap diagnosis (rec. 1):** artefact-probe AUC, lost-peptide attribution, held-out
   checkpoint curve. Under 4 A100-h, no training. This decides whether everything else waits.
2. **Sampler-aware evaluation of B (rec. 3) on 60926609 outputs:** energy score, calibration
   on ambiguous tracks, best-of-K vs mean, B2 with a random-column control, compared against a
   4-seed plain ensemble. Under 2 A100-h post hoc, plus the ensemble if one is not already
   available.
3. **Re-binned merged training (rec. 2)** with early stopping on held-out 8 Th peptides,
   about 8 A100-h. If it closes most of the gap, retrain A and B on that data, then try K-chain
   search with MBR (rec. 4). Validate across the PXD046283/046285 narrow/wide pair and HYE
   ratios.
