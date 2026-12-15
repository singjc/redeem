#!/bin/bash
#SBATCH -t 08:00:00
#SBATCH --mem=160G
#SBATCH -c 32
#SBATCH --gres=gpu:a100:1
#SBATCH -J dq-discovery
#SBATCH -o logs/discovery.%j.out
# Discovery benchmark on a wide-window run, no outside IDs: Sage wide_window search of the raw run
# (the baseline), its target candidates up to CAND_Q (entrapment kept) become queries, dquartic
# deconvolutes them and Sage re-searches the pseudo-spectra. Reports peptides at 1% for the
# baseline, the pseudo-spectra, and their union, each with entrapment hits.
# Env: RAW, STORE, MODEL (run dir), TAG, INSTRUMENT, CAND_Q (default 0.1).
set -uo pipefail
W=/nfs/research/juan/singj/dquartic
cd "$W"
S=redeem/redeem-dquartic/scripts
OUT=runs/discovery_${TAG:-$SLURM_JOB_ID}
mkdir -p "$OUT/direct"
module load singularityce/4.1.0 cuda/12.2.0
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}
TRFP=/hps/nobackup/juan/pride/reanalysis/singularity/depot.galaxyproject.org-singularity-thermorawfileparser-1.4.5--h05cac1d_1.img
SAGE=/nfs/research/juan/singj/raw_reanalysis_pilot_20261204/bin/sage-v0.15.0-beta.1/sage
FASTA=/nfs/research/juan/singj/opendia/proteobench-astral-entrapment/fasta/ProteoBenchFASTA_Entrapment_Human_with_contaminants_entrapment_pep.fasta
CKPT=/nfs/research/juan/singj/foundation_model/experiments/redeem_f2h_rt_harmonized_20261113/runs/rtharm_ep60_resume7_seed20261006_initdefault_4ea9cdecb472_49531653/model/best_forward
MZML=$OUT/direct/$(basename "${RAW%.*}").mzML
[ -s "$MZML" ] || singularity exec --cleanenv -B /nfs/research/juan/singj -B /hps/nobackup/juan $TRFP \
  ThermoRawFileParser.sh -i "$RAW" -o "$OUT/direct" -f=2 -L=1,2 > "$OUT/direct/trfp.log" 2>&1
cat > "$OUT/direct/config.json" <<EOF
{"database": {"bucket_size": 16384, "fragment_min_mz": 150.0, "fragment_max_mz": 2000.0,
  "enzyme": {"missed_cleavages": 2, "cleave_at": "KR", "restrict": "P"},
  "static_mods": {"C": 57.021464}, "variable_mods": {"M": [15.9949]}, "max_variable_mods": 2,
  "decoy_tag": "DECOY_", "generate_decoys": true, "fasta": "$FASTA"},
 "deisotope": true, "chimera": true, "wide_window": true, "max_fragment_charge": 2, "report_psms": 5,
 "precursor_tol": {"ppm": [-10, 10]}, "fragment_tol": {"ppm": [-20, 20]},
 "isotope_errors": [-1, 3], "mzml_paths": ["$MZML"], "predict_rt": true}
EOF
[ -s "$OUT/direct/results.sage.tsv" ] || $SAGE "$OUT/direct/config.json" -o "$OUT/direct" --batch-size 32 2>&1 | tail -2
python3 $S/sage_queries.py "$OUT/direct/results.sage.tsv" "$OUT/candidates.tsv" "${CAND_Q:-0.1}" all
[ -s "$OUT/library.parquet" ] || bin/dquartic-cuda library --queries "$OUT/candidates.tsv" --checkpoint $CKPT \
  --out "$OUT/library.parquet" --instrument "Orbitrap Astral" --nce 25 --batch 64 2>&1 | tail -1
STORE=$STORE QUERIES=$OUT/candidates.tsv MODEL=$MODEL LIB=$OUT/library.parquet TAG=discovery_${TAG:-$SLURM_JOB_ID}_pseudo DEVICE=0 \
  bash $S/codon_pseudo_search.sbatch ${INSTRUMENT:+--instrument "$INSTRUMENT"}
python3 - "$OUT/direct/results.sage.tsv" "runs/search_discovery_${TAG:-$SLURM_JOB_ID}_pseudo" <<'EOF'
import csv, re, sys
bare = lambda s: re.sub(r"[^A-Z]", "", re.sub(r"\[.*?\]", "", s))
def peps(path):
    ok = {}
    for r in csv.DictReader(open(path), delimiter="\t"):
        if r["label"] == "1" and float(r["spectrum_q"]) <= 0.01:
            ok[bare(r["peptide"])] = "_p_target" in r["proteins"]
    return ok
d, m, w = peps(sys.argv[1]), peps(f"{sys.argv[2]}/sage_model/results.sage.tsv"), peps(f"{sys.argv[2]}/sage_raw/results.sage.tsv")
print("set\tpeptides_1pct\tentrapment")
for name, s in [("direct wide_window", d), ("pseudo (model)", m), ("pseudo (raw window)", w), ("direct + model", {**d, **m}), ("model only", {k: v for k, v in m.items() if k not in d})]:
    print(f"{name}\t{len(s)}\t{sum(s.values())}")
EOF
