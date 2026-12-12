#!/bin/bash
#SBATCH -t 02:00:00
#SBATCH --mem=96G
#SBATCH -c 32
#SBATCH -J dquartic-extract
#SBATCH -o logs/extract.%j.out
# Phase-1 extraction smoke on one TimSim diaPASEF run and one Astral run.
set -euo pipefail
W=/nfs/research/juan/singj/dquartic
OUT=$W/runs/extract_${SLURM_JOB_ID}
mkdir -p "$OUT"
cd "$W"

# TimSim: 150k realized precursors in a 30 s run (31 MS1 frames), so 16 scans per trace.
T=/nfs/research/juan/singj/OpenMS-TimSim-Fixture/studies/bulk_1x1_150k_smoke_v1
zcat $T/run_realized_truth/001_C001.tsv.gz | awk -F'\t' 'NR==1{for(i=1;i<=NF;i++)h[$i]=i; print "precursor_id\tmz\tcharge\trt"; next}
  {print $h["precursor_key"]"\t"$h["PrecursorMz"]"\t"$h["PrecursorCharge"]"\t"$h["RealizedRTApex"]}' > $OUT/timsim.queries.tsv
/usr/bin/time -v bin/dquartic-extract --raw $T/OpenSwathTimSim_control_001/OpenSwathTimSim_control_001.d \
  --queries $OUT/timsim.queries.tsv --out $OUT/timsim.parquet --scans 16 2> $OUT/timsim.log || true
tail -n 30 $OUT/timsim.log

# Astral 15 min, 50 ng HeLa: OpenDIA results (targets + decoys) as queries.
A=/nfs/research/juan/singj/opendia/proteobench-astral-entrapment
awk -F'\t' 'NR==1{for(i=1;i<=NF;i++)h[$i]=i; print "precursor_id\tmz\tcharge\trt"; next}
  {print ($h["decoy"]==1?"DECOY_":"")$h["FullPeptideName"]"/"$h["Charge"]"\t"$h["mz"]"\t"$h["Charge"]"\t"$h["RT"]}' \
  $A/experiments/proteobench_astral_entrapment_opendia_v1/restart_prepared_61501469_human01_62097573/results-inferred/workflow.inferred.results.tsv \
  > $OUT/astral.queries.tsv
module load dotnet-core-sdk/8.0.17
export DOTNET_ROOT=$(dirname "$(readlink -f "$(which dotnet)")")
/usr/bin/time -v bin/dquartic-extract --raw $A/transfer/raw/LFQ_Astral_DIA_15min_50ng_Human_01.raw \
  --queries $OUT/astral.queries.tsv --out $OUT/astral.parquet 2> $OUT/astral.log || true
tail -n 30 $OUT/astral.log

venv/bin/python redeem/redeem-dquartic/scripts/inspect_traces.py $OUT/*.parquet
