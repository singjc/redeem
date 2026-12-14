#!/bin/bash
#SBATCH -t 04:00:00
#SBATCH --mem=32G
#SBATCH -c 8
#SBATCH --gres=gpu:a100:1
#SBATCH -J dquartic-corpus-lib
#SBATCH -o logs/corpus_lib.%j.out
# One predicted library for the union of runs/corpus/*.queries.tsv (precursor ids are shared
# across runs), from the production foundation checkpoint.
set -uo pipefail
W=/nfs/research/juan/singj/dquartic
cd "$W"
module load cuda/12.2.0
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}
CKPT=/nfs/research/juan/singj/foundation_model/experiments/redeem_f2h_rt_harmonized_20261113/runs/rtharm_ep60_resume7_seed20261006_initdefault_4ea9cdecb472_49531653/model/best_forward
U=runs/corpus/union.queries.tsv
awk 'FNR == 1 { if (NR == 1) print; next } !seen[$1]++' runs/corpus/*.queries.tsv > $U
echo "union: $(($(wc -l < $U) - 1)) precursors"
bin/dquartic-cuda library --queries $U --checkpoint $CKPT --out runs/corpus/union.library.parquet \
  --instrument "Orbitrap Astral" --nce 25 --batch 64
