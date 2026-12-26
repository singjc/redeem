#!/bin/bash
# DESIGN.md "Diffusion v3": window-blind per-candidate source prior, trained from scratch, then
# step/eta sweeps with teacher sigmas, and 8 Th discovery at 8 and 32 sampler steps.
# Run from the Codon work directory with a pinned source and binary dir:
#   DQ_SOURCE=experiments/<sha>/src DQ_BIN_DIR=experiments/<sha>/bin bash <script> <build-job|none>
set -euo pipefail
: "${DQ_SOURCE:?}" "${DQ_BIN_DIR:?}"
export DQ_SOURCE DQ_BIN_DIR
build=$1
dep=(); [ "$build" != none ] && dep=(--dependency="afterok:$build")
s=$DQ_SOURCE/redeem-dquartic/scripts
ft=(--batch 16 --lr 1e-3 --mix-prob 0.5 --prior-diffusion --prior-dim 64 --prior-layers 3 --sample-steps 8)
sub() { local j; j=$(sbatch --parsable --mem=128G "$@"); echo "${j%%;*}"; }

# From scratch: 2 epochs (checkpoints are written at each epoch end).
t=$(sub "${dep[@]}" --time=2-00:00:00 --job-name=dq-prior "$s/codon_train_joint.sbatch" --epochs 2 "${ft[@]}")
best=runs/train_joint_$t/best.safetensors
for eta in 0 1; do
  extra=(); [ $eta = 0 ] && extra=(--sweep-teacher 0.05,0.2,1,5,20)
  sw=$(sub --dependency="afterany:$t" --time=12:00:00 --job-name=dq-sweep-prior-eta$eta "$s/codon_train_joint.sbatch" \
    --epochs 0 "${ft[@]}" --eta $eta --init $best --sweep-steps 1,8,32 "${extra[@]}")
  echo "sweep eta $eta: $sw"
done
e8=$(sbatch --parsable --dependency="afterany:$t" --job-name=dq-prior-eval8 "$s/codon_joint_eval.sbatch" "$t" step8 --steps 8)
e32=$(sbatch --parsable --dependency="afterany:$t" --job-name=dq-prior-eval32 "$s/codon_joint_eval.sbatch" "$t" step32 --steps 32)
echo "train $t  eval8 ${e8%%;*}  eval32 ${e32%%;*}"
