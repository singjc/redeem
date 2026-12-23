#!/bin/bash
#SBATCH -t 08:00:00
#SBATCH --mem=96G
#SBATCH -c 32
#SBATCH -J dquartic-newdata
#SBATCH -o logs/newdata.%j.out
# Unseen-dataset benchmark: PXD046285 (Guzman et al. 2024, HEK, 60 min, Orbitrap Astral; other lab,
# gradient and load than the ProteoBench training runs). Downloads two 2 Th replicates and one real
# 8 Th wide-window run, extracts dquartic stores, and builds queries from a Sage search of the 2 Th
# run (2 Th DIA is DDA-like). Library and evaluation are separate GPU jobs (see README).
set -uo pipefail
W=/nfs/research/juan/singj/dquartic
D=$W/data/PXD046285
OUT=$W/runs/pxd046285
mkdir -p "$D" "$OUT" && cd "$W"
FTP=ftp://ftp.pride.ebi.ac.uk/pride/data/archive/2024/02/PXD046285
P=20221021_OLEP06_NeoOLY1_FH_60min_EasySpray_PepMap_75cm_60min_240kMS1_DIA
declare -A RUN=([n01]=${P}2Th_3p5ms_Loop1s_100ng_01 [n02]=${P}2Th_3p5ms_Loop1s_100ng_02 [w8]=${P}8Th_14ms_Loop1s_100ng_01)
for k in n01 n02 w8; do
  f=$D/${RUN[$k]}.raw
  [ -s "$f" ] || curl -sS --retry 10 --retry-delay 30 -C - -o "$f" "$FTP/${RUN[$k]}.raw" || exit 1
done
ls -la "$D"

module load dotnet-core-sdk/8.0.17
export DOTNET_ROOT=$(dirname "$(readlink -f "$(which dotnet)")")
for k in n01 n02 w8; do
  [ -s $OUT/$k.parquet ] || bin/dquartic extract --raw $D/${RUN[$k]}.raw --out $OUT/$k.parquet 2>&1 | tail -2
done
du -sh $OUT/*.parquet

# Queries: Sage on the 2 Th run (DDA-like; wide_window because DIA scans carry the window centre,
# not the precursor m/z), 1% spectrum q, best PSM per precursor.
module load singularityce/4.1.0
TRFP=/hps/nobackup/juan/pride/reanalysis/singularity/depot.galaxyproject.org-singularity-thermorawfileparser-1.4.5--h05cac1d_1.img
SAGE=/nfs/research/juan/singj/raw_reanalysis_pilot_20261204/bin/sage-v0.15.0-beta.1/sage
FASTA=/nfs/research/juan/singj/opendia/proteobench-astral-entrapment/fasta/ProteoBenchFASTA_Entrapment_Human_with_contaminants_entrapment_pep.fasta
mkdir -p $OUT/sage
[ -s $OUT/sage/${RUN[n01]}.mzML ] || singularity exec --cleanenv -B /nfs/research/juan/singj $TRFP \
  ThermoRawFileParser.sh -i $D/${RUN[n01]}.raw -o $OUT/sage -f=2 -L=1,2 > $OUT/sage/trfp.log 2>&1
cat > $OUT/sage/config.json <<EOF
{"database": {"bucket_size": 16384, "fragment_min_mz": 150.0, "fragment_max_mz": 2000.0,
  "enzyme": {"missed_cleavages": 2, "cleave_at": "KR", "restrict": "P"},
  "static_mods": {"C": 57.021464}, "variable_mods": {"M": [15.9949]}, "max_variable_mods": 2,
  "decoy_tag": "DECOY_", "generate_decoys": true, "fasta": "$FASTA"},
 "deisotope": true, "chimera": true, "wide_window": true, "max_fragment_charge": 2, "report_psms": 3,
 "precursor_tol": {"ppm": [-10, 10]}, "fragment_tol": {"ppm": [-20, 20]},
 "isotope_errors": [-1, 3], "mzml_paths": ["$OUT/sage/${RUN[n01]}.mzML"], "predict_rt": true}
EOF
[ -s $OUT/sage/results.sage.tsv ] || $SAGE $OUT/sage/config.json -o $OUT/sage --batch-size 32 2>&1 | tail -3
python3 - $OUT/sage/results.sage.tsv $OUT/queries.tsv <<'PY'
import csv, re, sys
best = {}
for r in csv.DictReader(open(sys.argv[1]), delimiter="\t"):
    if r["label"] != "1" or float(r["spectrum_q"]) > 0.01 or "_p_target" in r["proteins"]:
        continue
    seq = re.sub(r"M\[\+15\.99\d*\]", "M(UniMod:35)", re.sub(r"C\[\+57\.02\d*\]", "C(UniMod:4)", r["peptide"]))
    if "[" in seq:
        continue
    z = int(r["charge"]); key = f"{seq}/{z}"
    if key not in best or float(r["hyperscore"]) > best[key][0]:
        mz = (float(r["calcmass"]) + z * 1.007276) / z
        best[key] = (float(r["hyperscore"]), mz, z, float(r["rt"]) * 60)
with open(sys.argv[2], "w") as f:
    f.write("precursor_id\tmz\tcharge\trt\n")
    for k, (_, mz, z, rt) in sorted(best.items()):
        f.write(f"{k}\t{mz:.4f}\t{z}\t{rt:.3f}\n")
print("queries:", len(best))
PY
rm -f $OUT/sage/*.mzML
