#!/bin/bash
#SBATCH -J dq-headroom-sage
#SBATCH -c 16
#SBATCH --mem=160G
#SBATCH -t 06:00:00
#SBATCH -o logs/dq-headroom-sage.%j.out
set -euo pipefail
W=/nfs/research/juan/singj/dquartic; cd "$W"
SAGE=/nfs/research/juan/singj/raw_reanalysis_pilot_20261204/bin/sage-v0.15.0-beta.1/sage
FASTA=/nfs/research/juan/singj/opendia/proteobench-astral-entrapment/fasta/ProteoBenchFASTA_Entrapment_Human_with_contaminants_entrapment_pep.fasta
for x in fallback concat oracle_restore; do
  out=runs/headroom_$x; mkdir -p "$out/sage_model"
  cp runs/headroom_build/$x.mgf "$out/model.mgf"
  cat > "$out/sage_model.json" <<EOF
{"database":{"bucket_size":16384,"fragment_min_mz":150.0,"fragment_max_mz":2000.0,"enzyme":{"missed_cleavages":2,"cleave_at":"KR","restrict":"P"},"static_mods":{"C":57.021464},"variable_mods":{"M":[15.9949]},"max_variable_mods":2,"decoy_tag":"DECOY_","generate_decoys":true,"fasta":"$FASTA"},"deisotope":true,"chimera":false,"max_fragment_charge":2,"report_psms":1,"precursor_tol":{"ppm":[-10,10]},"fragment_tol":{"ppm":[-20,20]},"isotope_errors":[-1,3],"mzml_paths":["$out/model.mgf"],"predict_rt":false}
EOF
  $SAGE "$out/sage_model.json" -o "$out/sage_model" --batch-size 32
  ln -sfn "$W/runs/search_discovery_pxd046285_w8/direct/sage_raw" "$out/sage_raw"
  "$W/venv/bin/python" redeem-dquartic/scripts/compare_discovery.py runs/discovery_pxd046285_w8/direct/results.sage.tsv "$out" > "$out/compare.txt"
done
