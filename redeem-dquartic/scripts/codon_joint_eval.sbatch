#!/bin/bash
#SBATCH -t 12:00:00
#SBATCH --mem=160G
#SBATCH -c 32
#SBATCH --gres=gpu:a100:1
#SBATCH -J dq-joint-eval
#SBATCH -o logs/joint_eval.%j.out
# sbatch --dependency=afterok:<train-id> <script> <train-id> [deconvolve-joint flags]
set -euo pipefail
cd /nfs/research/juan/singj/dquartic
train_id=$1
shift
suffix=${1:-}
if [[ "$suffix" == -* ]]; then
  suffix=
elif [ $# -gt 0 ]; then
  shift
fi
scripts=${DQ_SOURCE:-redeem}/redeem-dquartic/scripts
export STORE=runs/pxd046285/w8.parquet
export QUERIES=runs/discovery_pxd046285_w8_nolibneg_long_feat/candidates.tsv
export MODEL=runs/train_joint_$train_id
export TAG=joint_${train_id}_${suffix:-$SLURM_JOB_ID}
export DEVICE=0 SUBCMD=deconvolve-joint MODES=model
export RAW_FROM=runs/search_discovery_pxd046285_w8_nolibneg_long_feat_pseudo
unset LIB FASTA
bash "$scripts/codon_pseudo_search.sbatch" "$@"
venv/bin/python "$scripts/compare_discovery.py" \
  runs/discovery_pxd046285_w8/direct/results.sage.tsv "runs/search_$TAG" \
  | tee "runs/search_$TAG/discovery.tsv"
