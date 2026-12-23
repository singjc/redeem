#!/bin/bash
#SBATCH -t 5-00:00:00
#SBATCH --mem=256G
#SBATCH -c 16
#SBATCH --gres=gpu:h200:1
#SBATCH -J dq-pretrain
#SBATCH -o logs/train.%j.out
# Long corpus pretrain on every runs/corpus store with queries (pretrain_args.py, resolved at job
# start so queries made by earlier jobs are included). Extra arguments go to `train`.
set -uo pipefail
W=/nfs/research/juan/singj/dquartic
cd "$W"
module load cuda/12.2.0
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}
eval "$(python3 redeem/redeem-dquartic/scripts/pretrain_args.py runs/corpus/manifest.tsv)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
bin/dquartic-cuda train --store "$STORE" --queries "$QUERIES" --instrument "$INSTRUMENT" \
  --instrument-vocab /nfs/research/juan/singj/foundation_acquisition_metadata_20261210/export_51262141/instrument_context_vocab.tsv \
  --out runs/train_${SLURM_JOB_ID} "$@" 2>&1
