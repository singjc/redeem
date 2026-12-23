#!/bin/bash
# Run from the Codon work directory with a pinned source and build dependency.
# DQ_SOURCE=... DQ_BIN_DIR=... bash <script> <build-job> <arm> [train-joint flags]
set -euo pipefail
: "${DQ_SOURCE:?}" "${DQ_BIN_DIR:?}"
export DQ_SOURCE DQ_BIN_DIR
build=$1
arm=$2
shift 2
scripts=$DQ_SOURCE/redeem-dquartic/scripts
job=$(sbatch --parsable --dependency="afterok:$build" --time=12:00:00 --job-name="dq-$arm" \
  "$scripts/codon_train_joint.sbatch" --epochs 3 --max-steps 3000 "$@")
job=${job%%;*}
printf 'train %s %s\n' "$arm" "$job"
eval_job=$(sbatch --parsable --dependency="afterok:$job" --job-name="dq-$arm-eval" \
  "$scripts/codon_joint_eval.sbatch" "$job")
printf 'eval %s %s\n' "$arm" "$eval_job"
