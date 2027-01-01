#!/bin/bash
# Multiple-hypothesis diffusion test on the design-2 source-diffusion model B (train 62885035).
# Per eta: K=4 chains at 8 steps, every chain written as its own spectrum (--emit-chains) and
# searched alone; then the chains plus B's 1-step spectra searched together (joint FDR), so Sage
# picks whichever hypothesis identifies. Baselines: B 1-step 33,074, B 8-step 19,645 peptides.
# Run from the Codon work directory:
#   DQ_SOURCE=experiments/<sha>/src DQ_BIN_DIR=experiments/<sha>/bin bash <script> <build-job|none>
set -euo pipefail
: "${DQ_SOURCE:?}" "${DQ_BIN_DIR:?}"
export DQ_SOURCE DQ_BIN_DIR
cd /nfs/research/juan/singj/dquartic
dep=(); [ "$1" != none ] && dep=(--dependency="afterok:$1")
s=$DQ_SOURCE/redeem-dquartic/scripts
B=62885035 K=${K:-4} STEPS=${STEPS:-8}
for eta in ${ETAS:-0 1}; do
  tag=mh${STEPS}x${K}e$eta
  e=$(sbatch --parsable "${dep[@]}" --job-name=dq-mh-$tag "$s/codon_joint_eval.sbatch" "$B" "$tag" \
    --steps "$STEPS" --samples "$K" --emit-chains --eta "$eta"); e=${e%%;*}
  c=$(sbatch --parsable --dependency="afterok:$e" --job-name=dq-mh-$tag-plus1 "$s/codon_concat_search.sbatch" \
    "runs/search_joint_${B}_${tag}_plus1" "runs/search_joint_${B}_step1/model.mgf" "runs/search_joint_${B}_${tag}/model.mgf")
  echo "eta $eta samples $e plus1 ${c%%;*}"
done
