#!/bin/bash
# One-epoch narrow-target fine-tune, one-shot discovery eval, and separation audit.
# Run from the Codon work directory with a pinned source and binary dir:
#   DQ_SOURCE=experiments/<sha>/src DQ_BIN_DIR=experiments/<sha>/bin bash <script> <build-job|none>
set -euo pipefail
: "${DQ_SOURCE:?}" "${DQ_BIN_DIR:?}"
export DQ_SOURCE DQ_BIN_DIR
build=$1
dep=(); [ "$build" != none ] && dep=(--dependency="afterok:$build")
s=$DQ_SOURCE/redeem-dquartic/scripts
sub() { local j; j=$(sbatch --parsable --mem=128G "$@"); echo "${j%%;*}"; }

# Fine-tune the plain joint model for one epoch with the narrowed target.
t=$(sub "${dep[@]}" --time=1-06:00:00 --job-name=dq-narrow \
  "$s/codon_train_joint.sbatch" --epochs 1 --batch 16 --lr 3e-4 --mix-prob 0.5 \
  --narrow-target 0.8 --init runs/train_joint_59546507/best.safetensors)

# This is a one-shot model, so evaluate only sampler step 1.
e=$(sbatch --parsable --dependency="afterany:$t" --job-name=dq-narrow-eval \
  "$s/codon_joint_eval.sbatch" "$t" step1 --steps 1)
e=${e%%;*}

R=runs/search_discovery_pxd046285_w8_nolibneg_long_feat_pseudo
a=$(sbatch --parsable --dependency="afterany:$e" -J dq-narrow-audit --time=3:00:00 --mem=96G -c 2 \
  -o logs/sepaudit.%j.out --wrap="venv/bin/python analysis/separation_audit.py analysis/sepaudit_narrow raw=$R:raw.parquet sq=$R plain=runs/search_joint_60235673_steps_1 narrow=runs/search_joint_${t}_step1")
a=${a%%;*}

echo "train $t  eval $e  audit $a"
