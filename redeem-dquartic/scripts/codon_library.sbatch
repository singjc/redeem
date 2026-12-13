#!/bin/bash
#SBATCH -t 01:00:00
#SBATCH --mem=32G
#SBATCH -c 8
#SBATCH --gres=gpu:a100:1
#SBATCH -J dquartic-library
#SBATCH -o logs/library.%j.out
# Predicted fragment library for the Astral queries from the production foundation checkpoint
# (prod_rtharm_resume7_49531653 best_forward = epoch 50, the production model's best checkpoint).
set -uo pipefail
W=/nfs/research/juan/singj/dquartic
cd "$W"
module load cuda/12.2.0
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}
CKPT=${CKPT:-/nfs/research/juan/singj/foundation_model/experiments/redeem_f2h_rt_harmonized_20261113/runs/rtharm_ep60_resume7_seed20261006_initdefault_4ea9cdecb472_49531653/model/best_forward}
QUERIES=${QUERIES:-runs/pairs_52748104/astral.train_queries.tsv}
OUT=${OUT:-runs/astral/library_prod49531653_ep50.parquet}
bin/dquartic-cuda library --queries $QUERIES --checkpoint $CKPT --out $OUT --instrument "Orbitrap Astral" --nce 25 --batch 64 "$@"
