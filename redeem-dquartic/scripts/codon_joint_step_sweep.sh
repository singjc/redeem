#!/bin/bash
# Submit held-out PXD046285 8 Th evaluations for one training checkpoint.
# Usage: codon_joint_step_sweep.sh <training-job-id> [steps,...]
set -euo pipefail
: "${DQ_SOURCE:?}" "${DQ_BIN_DIR:?}"
train_id=$1
step_list=${2:-1,4,8}
scripts=$DQ_SOURCE/redeem-dquartic/scripts
IFS=, read -ra steps <<< "$step_list"
for step in "${steps[@]}"; do
  tag="steps_${step}"
  job=$(sbatch --parsable --dependency="afterok:$train_id" --job-name="dq-joint-$step" \
    "$scripts/codon_joint_eval.sbatch" "$train_id" "$tag" --steps "$step")
  printf 'steps=%s eval=%s\n' "$step" "${job%%;*}"
done
