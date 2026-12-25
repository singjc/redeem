#!/bin/bash
# DESIGN.md "Design 2 as implemented": source-space diffusion fine-tune from the plain base, then
# step/eta sweeps with teacher sigmas, and 8 Th discovery at 1 and 8 sampler steps.
# Run from the Codon work directory with a pinned source and binary dir:
#   DQ_SOURCE=experiments/<sha>/src DQ_BIN_DIR=experiments/<sha>/bin bash <script> <build-job|none>
set -euo pipefail
: "${DQ_SOURCE:?}" "${DQ_BIN_DIR:?}"
export DQ_SOURCE DQ_BIN_DIR
build=$1
dep=(); [ "$build" != none ] && dep=(--dependency="afterok:$build")
s=$DQ_SOURCE/redeem-dquartic/scripts
base=runs/train_joint_59546507/best.safetensors
ft=(--batch 16 --lr 3e-4 --mix-prob 0.5 --source-diffusion)
sub() { local j; j=$(sbatch --parsable --mem=128G "$@"); echo "${j%%;*}"; }

t=$(sub "${dep[@]}" --time=2-00:00:00 --job-name=dq-ft-src "$s/codon_train_joint.sbatch" \
  --epochs 1 "${ft[@]}" --init $base)
best=runs/train_joint_$t/best.safetensors
for eta in 0 1; do
  extra=(); [ $eta = 0 ] && extra=(--sweep-teacher 0.05,0.2,1,5,20)
  sw=$(sub --dependency="afterok:$t" --time=12:00:00 --job-name=dq-sweep-src-eta$eta "$s/codon_train_joint.sbatch" \
    --epochs 0 "${ft[@]}" --eta $eta --init $best --sweep-steps 1,8,32 "${extra[@]}")
  echo "sweep eta $eta: $sw"
done
e1=$(sbatch --parsable --dependency="afterok:$t" --job-name=dq-src-eval1 "$s/codon_joint_eval.sbatch" "$t" step1 --steps 1)
e8=$(sbatch --parsable --dependency="afterok:$t" --job-name=dq-src-eval8 "$s/codon_joint_eval.sbatch" "$t" step8 --steps 8)
echo "train $t  eval1 ${e1%%;*}  eval8 ${e8%%;*}"
