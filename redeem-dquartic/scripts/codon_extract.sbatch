#!/bin/bash
#SBATCH -t 02:00:00
#SBATCH --mem=96G
#SBATCH -c 32
#SBATCH -J dquartic-extract
#SBATCH -o logs/extract.%j.out
# Phase-1 run-store smoke on one TimSim diaPASEF run and one Astral run.
set -uo pipefail
W=/nfs/research/juan/singj/dquartic
OUT=$W/runs/extract_${SLURM_JOB_ID}
mkdir -p "$OUT"
cd "$W"
INSPECT="venv/bin/python redeem/redeem-dquartic/scripts/inspect_traces.py"

# TimSim: 150k realized precursors in a 30 s run (31 MS1 frames), so 16 scans per window.
T=/nfs/research/juan/singj/OpenMS-TimSim-Fixture/studies/bulk_1x1_150k_smoke_v1
D=$T/OpenSwathTimSim_control_001/OpenSwathTimSim_control_001.d
zcat $T/run_realized_truth/001_C001.tsv.gz | awk -F'\t' 'NR==1{for(i=1;i<=NF;i++)h[$i]=i; print "precursor_id\tmz\tcharge\trt"; next}
  {print $h["precursor_key"]"\t"$h["PrecursorMz"]"\t"$h["PrecursorCharge"]"\t"$h["RealizedRTApex"]}' > $OUT/timsim.queries.tsv
/usr/bin/time -v bin/dquartic extract --raw $D --out $OUT/timsim.parquet 2> $OUT/timsim.log
grep -v -E '^\s' $OUT/timsim.log; bin/dquartic pairs --store $OUT/timsim.parquet --queries $OUT/timsim.queries.tsv --merge 0 --scans 16; grep -E 'Elapsed|Maximum resident' $OUT/timsim.log
du -sh $D $OUT/timsim.parquet
$INSPECT $OUT/timsim.parquet $OUT/timsim.queries.tsv 16

# Astral 15 min, 50 ng HeLa: OpenDIA results (targets + decoys) as queries.
A=/nfs/research/juan/singj/opendia/proteobench-astral-entrapment
RAW=$A/transfer/raw/LFQ_Astral_DIA_15min_50ng_Human_01.raw
awk -F'\t' 'NR==1{for(i=1;i<=NF;i++)h[$i]=i; print "precursor_id\tmz\tcharge\trt"; next}
  {print ($h["decoy"]==1?"DECOY_":"")$h["FullPeptideName"]"/"$h["Charge"]"\t"$h["mz"]"\t"$h["Charge"]"\t"$h["RT"]}' \
  $A/experiments/proteobench_astral_entrapment_opendia_v1/restart_prepared_61501469_human01_62097573/results-inferred/workflow.inferred.results.tsv \
  > $OUT/astral.queries.tsv
module load dotnet-core-sdk/8.0.17
export DOTNET_ROOT=$(dirname "$(readlink -f "$(which dotnet)")")
/usr/bin/time -v bin/dquartic extract --raw $RAW --out $OUT/astral.parquet 2> $OUT/astral.log
grep -v -E '^\s' $OUT/astral.log; bin/dquartic pairs --store $OUT/astral.parquet --queries $OUT/astral.queries.tsv --merge 0; grep -E 'Elapsed|Maximum resident' $OUT/astral.log
du -sh $RAW $OUT/astral.parquet
$INSPECT $OUT/astral.parquet $OUT/astral.queries.tsv 32
