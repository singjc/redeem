#!/bin/bash
#SBATCH -t 03:00:00
#SBATCH --mem=96G
#SBATCH -c 32
#SBATCH -J dquartic-queries
#SBATCH -o logs/queries.%A_%a.out
# Training queries for a DIA run: Sage wide_window search (DIA scans carry the
# window centre, not the precursor m/z), 1% spectrum q, best PSM per precursor ->
# runs/corpus/<name>.queries.tsv. One row of LIST (name<TAB>raw<TAB>fasta) per array task.
set -uo pipefail
W=/nfs/research/juan/singj/dquartic
cd "$W"
LIST=${1:?list}
IFS=$'\t' read -r NAME RAWF FASTA < <(sed -n "${SLURM_ARRAY_TASK_ID}p" "$LIST")
OUT=runs/corpus/sage_$NAME
mkdir -p "$OUT"
module load singularityce/4.1.0
TRFP=/hps/nobackup/juan/pride/reanalysis/singularity/depot.galaxyproject.org-singularity-thermorawfileparser-1.4.5--h05cac1d_1.img
SAGE=/nfs/research/juan/singj/raw_reanalysis_pilot_20261204/bin/sage-v0.15.0-beta.1/sage
# Thermo .raw is converted (and deleted after); mzML(.gz) and Bruker .d go to Sage as they are,
# with TOF tolerances.
PTOL=10 FTOL=20 INPUT=$RAWF
if [[ $RAWF == *.raw ]]; then
  STEM=$(basename "${RAWF%.*}") INPUT=$OUT/$STEM.mzML
  [ -s "$INPUT" ] || singularity exec --cleanenv -B /nfs/research/juan/singj -B /hps/nobackup/juan $TRFP \
    ThermoRawFileParser.sh -i "$RAWF" -o "$OUT" -f=2 -L=1,2 > "$OUT/trfp.log" 2>&1
else
  PTOL=20 FTOL=40
fi
cat > "$OUT/config.json" <<EOF
{"database": {"bucket_size": 16384, "fragment_min_mz": 150.0, "fragment_max_mz": 2000.0,
  "enzyme": {"missed_cleavages": 2, "cleave_at": "KR", "restrict": "P"},
  "static_mods": {"C": 57.021464}, "variable_mods": {"M": [15.9949]}, "max_variable_mods": 2,
  "decoy_tag": "DECOY_", "generate_decoys": true, "fasta": "$FASTA"},
 "deisotope": true, "chimera": true, "wide_window": true, "max_fragment_charge": 2, "report_psms": 3,
 "precursor_tol": {"ppm": [-$PTOL, $PTOL]}, "fragment_tol": {"ppm": [-$FTOL, $FTOL]},
 "isotope_errors": [-1, 3], "mzml_paths": ["$INPUT"], "predict_rt": true}
EOF
[ -s "$OUT/results.sage.tsv" ] || $SAGE "$OUT/config.json" -o "$OUT" --batch-size 32 2>&1 | tail -2
python3 redeem/redeem-dquartic/scripts/sage_queries.py "$OUT/results.sage.tsv" "runs/corpus/$NAME.queries.tsv"
if [[ $RAWF == *.raw ]]; then rm -f "$INPUT"; fi
