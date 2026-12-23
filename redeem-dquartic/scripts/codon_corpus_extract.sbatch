#!/bin/bash
#SBATCH -t 02:00:00
#SBATCH --mem=96G
#SBATCH -c 16
#SBATCH -J dquartic-corpus
#SBATCH -o logs/corpus.%A_%a.out
# Extract one manifest row (scripts/corpus_manifest.py) per array task into runs/corpus/<name>.parquet
# and record its window layout. sbatch --array=1-N%10 codon_corpus_extract.sbatch runs/corpus/manifest.tsv
set -uo pipefail
W=/nfs/research/juan/singj/dquartic
cd "$W"
MANIFEST=${1:?manifest}
IFS=$'\t' read -r NAME GROUP ROLE INST RAWF < <(sed -n "${SLURM_ARRAY_TASK_ID}p" "$MANIFEST")
mkdir -p runs/corpus
module load dotnet-core-sdk/8.0.17
export DOTNET_ROOT=$(dirname "$(readlink -f "$(which dotnet)")")
OUT=runs/corpus/$NAME.parquet
[ -s "$OUT" ] || bin/dquartic-corpus extract --raw "$RAWF" --out "$OUT" 2>&1 | tail -3 | tee runs/corpus/$NAME.log
# "read A MS1 + B MS2 scans in C windows" -> one summary row per run.
LINE=$(grep -m1 "windows" runs/corpus/$NAME.log)
printf "%s\t%s\t%s\t%s\t%s\t%s\n" "$NAME" "$GROUP" "$ROLE" "$INST" "$(du -m "$OUT" 2>/dev/null | cut -f1)MB" "$LINE" >> runs/corpus/summary.tsv
