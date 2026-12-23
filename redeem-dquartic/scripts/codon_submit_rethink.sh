#!/bin/bash
# DESIGN.md "Rethink" run plan: diagnostics D1/D2, option A (recycling) and option B (noised
# recycling), each fine-tuned from the same base as the plain/diffusion arms (60235673/60235674).
# Run from the Codon work directory with a pinned source and binary dir:
#   DQ_SOURCE=experiments/<sha>/src DQ_BIN_DIR=experiments/<sha>/bin bash <script> <build-job>
set -euo pipefail
: "${DQ_SOURCE:?}" "${DQ_BIN_DIR:?}"
export DQ_SOURCE DQ_BIN_DIR
build=$1
# Build job id "none": the pinned binaries already exist (Slurm rejects afterok on a purged job).
dep=(); [ "$build" != none ] && dep=(--dependency="afterok:$build")
s=$DQ_SOURCE/redeem-dquartic/scripts
base=runs/train_joint_59546507/best.safetensors
ft=(--batch 16 --lr 3e-4 --mix-prob 0.5)
sub() { local j; j=$(sbatch --parsable --mem=128G "$@"); echo "${j%%;*}"; }

# D1: teacher-forced diffusion (state from the true shares at t) on the 20-batch sweep set.
# SKIP_DIAG=1 resubmits only the A/B arms.
if [ "${SKIP_DIAG:-0}" != 1 ]; then
d1=$(sub "${dep[@]}" --time=06:00:00 --job-name=dq-d1-teacher "$s/codon_train_joint.sbatch" \
  --epochs 0 "${ft[@]}" --init runs/train_joint_60235674/best.safetensors --diffusion --sweep-teacher 0.1,0.25,0.5,1)
# D2: the plain arm on the same sweep set (the reference line the step sweeps lacked).
d2=$(sub "${dep[@]}" --time=06:00:00 --job-name=dq-d2-plain "$s/codon_train_joint.sbatch" \
  --epochs 0 "${ft[@]}" --init runs/train_joint_60235673/best.safetensors --sweep-steps 1)
echo "D1 $d1  D2 $d2"
fi

for arm in A B; do
  flags=(--recycle 3); [ $arm = B ] && flags+=(--recycle-noise 1.0)
  # 2 days: recycling runs ~0.3 steps/s (up to R + 1 passes per step), ~26-28 h for one epoch, and
  # checkpoints are only written at epoch end.
  t=$(sub "${dep[@]}" --time=2-00:00:00 --job-name=dq-ft-$arm "$s/codon_train_joint.sbatch" \
    --epochs 1 "${ft[@]}" --init $base "${flags[@]}")
  sw=$(sub --dependency="afterok:$t" --time=12:00:00 --job-name=dq-sweep-$arm "$s/codon_train_joint.sbatch" \
    --epochs 0 "${ft[@]}" --init runs/train_joint_$t/best.safetensors "${flags[@]}" --sweep-steps 0,1,2,3,4,5,6)
  e0=$(sbatch --parsable --dependency="afterok:$t" --job-name=dq-$arm-eval0 "$s/codon_joint_eval.sbatch" "$t" pass0 --steps 0)
  e3=$(sbatch --parsable --dependency="afterok:$t" --job-name=dq-$arm-eval3 "$s/codon_joint_eval.sbatch" "$t" pass3 --steps 3)
  echo "$arm train $t  sweep $sw  eval0 ${e0%%;*}  eval3 ${e3%%;*}"
  if [ $arm = B ]; then
    eb=$(sbatch --parsable --dependency="afterok:$t" --job-name=dq-B-chains "$s/codon_b_eval.sbatch" "$t")
    echo "B chains eval ${eb%%;*}"
  fi
done
