#!/bin/bash
#SBATCH -t 04:00:00
#SBATCH --mem=32G
#SBATCH -c 8
#SBATCH --gres=gpu:a100:1
#SBATCH -J dquartic-corpus-lib
#SBATCH -o logs/corpus_lib.%j.out
# One predicted library for the union of runs/corpus/*.queries.tsv (precursor ids are shared
# across runs), from the production foundation checkpoint. Env OUT (default union) and EXCLUDE (a
# queries file whose ids are already in another library, e.g. the earlier union.queries.tsv).
set -uo pipefail
W=/nfs/research/juan/singj/dquartic
cd "$W"
module load cuda/12.2.0
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}
CKPT=/nfs/research/juan/singj/foundation_model/experiments/redeem_f2h_rt_harmonized_20261113/runs/rtharm_ep60_resume7_seed20261006_initdefault_4ea9cdecb472_49531653/model/best_forward
OUT=${OUT:-union}
U=runs/corpus/$OUT.queries.tsv
awk 'FNR == 1 { if (NR == 1) print; next } !seen[$1]++' ${EXCLUDE:+$EXCLUDE} runs/corpus/*__*.queries.tsv \
  | awk -v n="$( [ -n "${EXCLUDE:-}" ] && wc -l < "$EXCLUDE" || echo 1)" 'NR == 1 || NR > n' > $U
echo "$OUT: $(($(wc -l < $U) - 1)) precursors"
bin/dquartic-cuda library --queries $U --checkpoint $CKPT --out runs/corpus/$OUT.library.parquet \
  --instrument "Orbitrap Astral" --nce 25 --batch 64
