#!/bin/bash
#SBATCH -t 01:00:00
#SBATCH --mem=96G
#SBATCH -c 32
#SBATCH -J dquartic-extract
#SBATCH -o logs/extract.%j.out
# Run store for one Astral replicate: sbatch codon_extract_astral.sbatch 02
set -uo pipefail
W=/nfs/research/juan/singj/dquartic
REP=${1:?replicate, e.g. 02}
A=/nfs/research/juan/singj/opendia/proteobench-astral-entrapment
mkdir -p "$W/runs/astral" && cd "$W"
module load dotnet-core-sdk/8.0.17
export DOTNET_ROOT=$(dirname "$(readlink -f "$(which dotnet)")")
bin/dquartic extract --raw $A/transfer/raw/LFQ_Astral_DIA_15min_50ng_Human_$REP.raw --out runs/astral/human$REP.parquet
du -sh runs/astral/human$REP.parquet
