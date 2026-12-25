#!/bin/bash
#SBATCH -t 06:00:00
#SBATCH --mem=160G
#SBATCH -c 32
#SBATCH -J dquartic-search
#SBATCH -o logs/search.%j.out
# End to end: deconvolute a store into pseudo-spectra (model and raw baseline), search both MGFs
# with Sage, and compare identifications. Env: STORE, QUERIES, MODEL, LIB (optional: without it no
# library presence filter, e.g. MS1-feature queries for a --no-lib-input model), TAG; extra arguments
# go to `deconvolve` (e.g. --steps 1 for diffusion models). SUBCMD=deconvolve-joint for joint
# models (then MODES=model: the raw baseline needs a per-query model config; RAW_FROM=runs/search_X
# links an earlier run's raw-window outputs for the same queries).
set -euo pipefail
W=/nfs/research/juan/singj/dquartic
cd "$W"
SAGE=/nfs/research/juan/singj/raw_reanalysis_pilot_20261204/bin/sage-v0.15.0-beta.1/sage
# Peptide-level FASTA: human targets plus entrapment peptides ("_p_target").
FASTA=${FASTA:-/nfs/research/juan/singj/opendia/proteobench-astral-entrapment/fasta/ProteoBenchFASTA_Entrapment_Human_with_contaminants_entrapment_pep.fasta}
OUT=runs/search_${TAG:-$SLURM_JOB_ID}
mkdir -p "$OUT"
if [ -n "${RAW_FROM:-}" ]; then
  ln -sfn "$W/$RAW_FROM/sage_raw" "$OUT/sage_raw"
  ln -sf "$W/$RAW_FROM/raw.mgf" "$OUT/raw.mgf"
fi
for mode in ${MODES:-model raw}; do
  extra=(); [ $mode = raw ] && extra=(--raw)
  [ -n "${LIB:-}" ] && extra+=(--library "$LIB" --min-coeluting 4)
  # DEVICE=0 (submit with --gres=gpu:a100:1) runs the CUDA build; default CPU.
  BIN=${DQ_BIN_DIR:-bin}/dquartic; [ "${DEVICE:-cpu}" != cpu ] && { module load cuda/12.2.0; export LD_LIBRARY_PATH=$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}; BIN=${DQ_BIN_DIR:-bin}/dquartic-cuda; }
  $BIN ${SUBCMD:-deconvolve} --device "${DEVICE:-cpu}" --store "$STORE" --queries "$QUERIES" --model "$MODEL" \
    --out "$OUT/$mode.parquet" --mgf "$OUT/$mode.mgf" \
    "${extra[@]}" "$@" 2>&1 | tail -2
  # Sage: Orbitrap/Astral tolerances, trypsin, CAM fixed, Met-ox variable (as the pilot std profile).
  cat > "$OUT/sage_$mode.json" <<EOF
{"database": {"bucket_size": 16384, "fragment_min_mz": 150.0, "fragment_max_mz": 2000.0,
  "enzyme": {"missed_cleavages": 2, "cleave_at": "KR", "restrict": "P"},
  "static_mods": {"C": 57.021464}, "variable_mods": {"M": [15.9949]}, "max_variable_mods": 2,
  "decoy_tag": "DECOY_", "generate_decoys": true, "fasta": "$FASTA"},
 "deisotope": true, "chimera": false, "max_fragment_charge": 2, "report_psms": 1,
 "precursor_tol": {"ppm": [-10, 10]}, "fragment_tol": {"ppm": [-20, 20]},
 "isotope_errors": [-1, 3], "mzml_paths": ["$OUT/$mode.mgf"], "predict_rt": false}
EOF
  # --write-pin is a bare flag (Sage writes results.sage.pin into the output dir); a path after it
  # would be read as another input file.
  sage_args=(); [ "${SAGE_WRITE_PIN:-0}" = 1 ] && sage_args+=(--write-pin)
  $SAGE "$OUT/sage_$mode.json" -o "$OUT/sage_$mode" --batch-size 32 "${sage_args[@]}" 2>&1 | tail -3
done
venv/bin/python redeem/redeem-dquartic/scripts/compare_search.py "$OUT"
