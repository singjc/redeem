#!/bin/bash
#SBATCH -t 08:00:00
#SBATCH --mem=64G
#SBATCH -c 16
#SBATCH --gres=gpu:a100:1
#SBATCH -J dquartic-train
#SBATCH -o logs/train.%j.out
# Train the share-regression baseline on Astral 2 Th narrow-to-wide pairs (merge 4/8/12).
set -uo pipefail
W=/nfs/research/juan/singj/dquartic
cd "$W"
module load cuda/12.2.0
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}
STORE=${STORE:-runs/extract_52743797/astral.parquet}
QUERIES=${QUERIES:-$(ls -t runs/pairs_*/astral.train_queries.tsv | head -1)}
OUT=runs/train_${SLURM_JOB_ID}
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
bin/dquartic-cuda train --store $STORE --queries $QUERIES --out $OUT "$@" 2>&1
