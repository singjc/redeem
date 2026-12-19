#!/bin/bash
#SBATCH -t 2-00:00:00
#SBATCH --mem=256G
#SBATCH -c 16
#SBATCH --gres=gpu:a100:1
#SBATCH -J dq-joint
#SBATCH -o logs/train_joint.%j.out
# Joint candidate model (DESIGN.md, experiment 1) on every narrow-window corpus store with
# queries (pretrain_args.py; train-joint drops stores with median window > --max-window).
# Extra arguments go to `train-joint` (experiment 2, hints: --library
# runs/astral/library_prod49531653_ep50.parquet,runs/corpus/union.library.parquet). Then the 8 Th
# discovery benchmark:
#   J=$(sbatch --parsable redeem/redeem-dquartic/scripts/codon_train_joint.sbatch --epochs 4)
#   sbatch --dependency=afterok:$J --export=ALL,RAW=...,STORE=...,MODEL=runs/train_joint_$J,\
#     TAG=pxd046285_w8_joint_feat,QUERY_SOURCE=features,SUBCMD=deconvolve-joint,MODES=model,\
#     RAW_FROM=runs/search_discovery_pxd046285_w8_nolibneg_long_feat_pseudo \
#     redeem/redeem-dquartic/scripts/codon_discovery.sbatch
# (RAW / STORE as for the earlier 8 Th feature runs. Reuse their Sage search and features first:
#   mkdir -p runs/discovery_pxd046285_w8_joint_feat && cd $_ &&
#   ln -s ../discovery_pxd046285_w8/direct direct && ln -s ../discovery_pxd046285_w8/features.tsv .)
set -uo pipefail
W=/nfs/research/juan/singj/dquartic
cd "$W"
module load cuda/12.2.0
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}
eval "$(python3 redeem/redeem-dquartic/scripts/pretrain_args.py runs/corpus/manifest.tsv)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
"${DQ_BIN_DIR:-bin}/dquartic-cuda" train-joint --store "$STORE" --queries "$QUERIES" \
  --out runs/train_joint_${SLURM_JOB_ID} "$@" 2>&1
