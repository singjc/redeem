#!/bin/bash
#SBATCH -J dq-headroom
#SBATCH -c 8
#SBATCH --mem=160G
#SBATCH -t 06:00:00
#SBATCH -o logs/dq-headroom.%j.out
set -euo pipefail
W=/nfs/research/juan/singj/dquartic
cd "$W"
$W/venv/bin/python analysis/headroom.py \
 --d runs/search_joint_63383312_step1/model.parquet \
 --a runs/search_joint_62885486_step1/model.parquet \
 --raw runs/search_discovery_pxd046285_w8_nolibneg_long_feat_pseudo/raw.parquet \
 --d-psms runs/search_joint_63383312_step1/sage_model/results.sage.tsv \
 --raw-psms runs/discovery_pxd046285_w8/direct/results.sage.tsv \
 --out runs/headroom_build
