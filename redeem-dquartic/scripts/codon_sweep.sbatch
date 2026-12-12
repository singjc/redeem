#!/bin/bash
#SBATCH -t 01:00:00
#SBATCH --mem=48G
#SBATCH -c 32
#SBATCH -J dquartic-sweep
#SBATCH -o logs/sweep.%j.out
# Store size / kept intensity vs --min-points on the Astral run.
set -uo pipefail
W=/nfs/research/juan/singj/dquartic
OUT=$W/runs/sweep_${SLURM_JOB_ID}
mkdir -p "$OUT"
cd "$W"
RAW=/nfs/research/juan/singj/opendia/proteobench-astral-entrapment/transfer/raw/LFQ_Astral_DIA_15min_50ng_Human_01.raw
Q=$(ls -t runs/extract_*/astral.queries.tsv | head -1)
module load dotnet-core-sdk/8.0.17
export DOTNET_ROOT=$(dirname "$(readlink -f "$(which dotnet)")")
for m in 1 2 3; do
  echo "== min_points=$m"
  bin/dquartic-extract --raw $RAW --out $OUT/astral.m$m.parquet --min-points $m --queries $Q 2>&1
done
