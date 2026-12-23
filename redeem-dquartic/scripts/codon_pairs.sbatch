#!/bin/bash
#SBATCH -t 01:00:00
#SBATCH --mem=32G
#SBATCH -c 32
#SBATCH -J dquartic-pairs
#SBATCH -o logs/pairs.%j.out
# Narrow-to-wide training pairs on the Astral 2 Th store: target stats and loader throughput vs merge.
set -uo pipefail
W=/nfs/research/juan/singj/dquartic
cd "$W"
STORE=${STORE:-runs/extract_52743797/astral.parquet}
OUT=runs/pairs_${SLURM_JOB_ID}
mkdir -p "$OUT"
# Training queries: OpenDIA target precursors at 1% FDR on this run.
awk -F'\t' 'NR==1{for(i=1;i<=NF;i++)h[$i]=i; print "precursor_id\tmz\tcharge\trt"; next}
  $h["decoy"]==0 && $h["m_score"]!="" && $h["m_score"]<=0.01 {print $h["FullPeptideName"]"/"$h["Charge"]"\t"$h["mz"]"\t"$h["Charge"]"\t"$h["RT"]}' \
  /nfs/research/juan/singj/opendia/proteobench-astral-entrapment/experiments/proteobench_astral_entrapment_opendia_v1/restart_prepared_61501469_human01_62097573/results-inferred/workflow.inferred.results.tsv \
  > $OUT/astral.train_queries.tsv
echo "queries: $(($(wc -l < $OUT/astral.train_queries.tsv) - 1))"
for m in 1 4 8 12; do
  bin/dquartic pairs --store $STORE --queries $OUT/astral.train_queries.tsv --merge $m 2>&1 | grep -v loaded
done
