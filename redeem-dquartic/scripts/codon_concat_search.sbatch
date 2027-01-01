#!/bin/bash
#SBATCH -t 06:00:00
#SBATCH --mem=160G
#SBATCH -c 32
#SBATCH -J dq-concat-search
#SBATCH -o logs/concat_search.%j.out
# One Sage search over several pseudo-spectrum MGFs (spectrum ids must be distinct across them),
# so FDR is controlled jointly, then compare_discovery. Same Sage config as codon_pseudo_search.
# Usage: sbatch codon_concat_search.sbatch <out dir> <mgf> [<mgf> ...]
set -euo pipefail
W=/nfs/research/juan/singj/dquartic
cd "$W"
SAGE=/nfs/research/juan/singj/raw_reanalysis_pilot_20261204/bin/sage-v0.15.0-beta.1/sage
FASTA=${FASTA:-/nfs/research/juan/singj/opendia/proteobench-astral-entrapment/fasta/ProteoBenchFASTA_Entrapment_Human_with_contaminants_entrapment_pep.fasta}
RAW_FROM=${RAW_FROM:-runs/search_discovery_pxd046285_w8_nolibneg_long_feat_pseudo}
scripts=${DQ_SOURCE:-redeem}/redeem-dquartic/scripts
out=$1; shift
mkdir -p "$out"
cat "$@" > "$out/model.mgf"
echo "spectra: $(grep -c '^BEGIN IONS' "$out/model.mgf")"
cat > "$out/sage_model.json" <<EOF
{"database": {"bucket_size": 16384, "fragment_min_mz": 150.0, "fragment_max_mz": 2000.0,
  "enzyme": {"missed_cleavages": 2, "cleave_at": "KR", "restrict": "P"},
  "static_mods": {"C": 57.021464}, "variable_mods": {"M": [15.9949]}, "max_variable_mods": 2,
  "decoy_tag": "DECOY_", "generate_decoys": true, "fasta": "$FASTA"},
 "deisotope": true, "chimera": false, "max_fragment_charge": 2, "report_psms": 1,
 "precursor_tol": {"ppm": [-10, 10]}, "fragment_tol": {"ppm": [-20, 20]},
 "isotope_errors": [-1, 3], "mzml_paths": ["$out/model.mgf"], "predict_rt": false}
EOF
$SAGE "$out/sage_model.json" -o "$out/sage_model" --batch-size 32 2>&1 | tail -3
ln -sfn "$W/$RAW_FROM/sage_raw" "$out/sage_raw"
venv/bin/python "$scripts/compare_discovery.py" runs/discovery_pxd046285_w8/direct/results.sage.tsv "$out" \
  | tee "$out/discovery.tsv"
rm -f "$out/model.mgf"  # large and reproducible from the inputs
