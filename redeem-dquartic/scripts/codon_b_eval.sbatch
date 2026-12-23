#!/usr/bin/env bash
#SBATCH -t 12:00:00
#SBATCH --mem=160G
#SBATCH -c 32
#SBATCH --gres=gpu:a100:1
#SBATCH -J dq-b-eval
#SBATCH -o logs/b_eval.%j.out
# End-to-end Option B uncertainty evaluation (K=8 chains, S=4 recycled passes).
# Usage: sbatch codon_b_eval.sbatch TRAIN_ID [extra deconvolve-joint flags]
set -euo pipefail
W=/nfs/research/juan/singj/dquartic
cd "$W"
train_id=$1; shift || true
source_dir=${DQ_SOURCE:-redeem}
export STORE=runs/pxd046285/w8.parquet
export QUERIES=runs/discovery_pxd046285_w8_nolibneg_long_feat/candidates.tsv
export MODEL=runs/train_joint_${train_id}
export TAG=b_eval_${train_id}_${SLURM_JOB_ID:-manual}
export DEVICE=0 SUBCMD=deconvolve-joint MODES=model
export RAW_FROM=runs/search_discovery_pxd046285_w8_nolibneg_long_feat_pseudo
export SAGE_WRITE_PIN=1
# Keep the pinned source and binaries used by other jobs untouched.
export DQ_SOURCE="$source_dir"
bash "$source_dir/redeem-dquartic/scripts/codon_pseudo_search.sbatch" \
  --steps 4 --samples 8 "$@"
venv/bin/python "$source_dir/redeem-dquartic/scripts/compare_discovery.py" \
  runs/discovery_pxd046285_w8/direct/results.sage.tsv "runs/search_$TAG" \
  | tee "runs/search_$TAG/discovery.tsv"
venv/bin/python "$source_dir/redeem-dquartic/scripts/summarize_joint_eval.py" \
  "runs/search_$TAG" | tee "runs/search_$TAG/summary.tsv"
venv/bin/python "$source_dir/redeem-dquartic/scripts/b_uncertainty_eval.py" \
  "runs/search_$TAG" | tee "runs/search_$TAG/b_uncertainty.tsv"
