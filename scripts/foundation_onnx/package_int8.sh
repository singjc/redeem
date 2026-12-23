#!/usr/bin/env bash
# Build an int8 Foundation ONNX release from a packaged fp32 release and its checkpoint.
#
# Usage: package_int8.sh <fp32_release_dir> <checkpoint_dir> <out_dir> <asset_name> [scope]
#
# Static int8 (QDQ, per-channel weights, calibrated activation scales; scope `all` or
# `backbone`, default `all`), so outputs do not depend on batch composition or padding.
# Calibration uses 256 random peptides (seed 11) disjoint from the 160 stress peptides (seed 7)
# used for the fidelity report. `expected/` holds the int8 model's own outputs, so downstream
# parity tests check integration exactly; fidelity to candle goes to PARITY.txt. Fails if more
# than 2% of the stress peptides change (>1e-4) when padded (full length, bucketed, mixed).
#
# Env: CARGO_TARGET_DIR (release examples, see package_release.sh), PYTHON (onnxruntime).
set -euo pipefail
fp32=${1:?fp32 release dir}
ckpt=${2:?checkpoint dir}
out=${3:?out dir}
name=${4:?asset name}
scope=${5:-all}
repo=$(cd "$(dirname "$0")/../.." && pwd)
target=${CARGO_TARGET_DIR:-$repo/target}
py=${PYTHON:-python3}
fixture=$target/release/examples/foundation_fixture_expected
tools=$repo/scripts/foundation_onnx
dest=$out/$name
[[ -x $fixture ]] || { echo "missing $fixture" >&2; exit 1; }
[[ ! -e $dest ]] || { echo "$dest exists" >&2; exit 1; }
mkdir -p "$dest"
cp "$fp32/manifest.json" "$fp32/instrument_contexts.tsv" "$dest/"

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
vocab=$("$py" -c 'import json, sys; print(json.load(open(sys.argv[1]))["instrument_vocabulary_size"])' \
  "$dest/manifest.json")
"$py" "$tools/foundation_stress_cases.py" "$work/calib.tsv" --n 256 --seed 11 --vocab "$vocab"
"$fixture" "$ckpt" "$work/calib.tsv" "$work/calib" >/dev/null
"$py" "$tools/foundation_stress_cases.py" "$work/stress.tsv" --vocab "$vocab"
"$fixture" "$ckpt" "$work/stress.tsv" "$work/stress_candle" >/dev/null

"$py" "$tools/foundation_int8.py" quantize "$fp32/model.onnx" "$dest/model.onnx" --mode static \
  --calib "$work/calib" --scope "$scope" --fp32-inputs 2>/dev/null
"$py" "$tools/foundation_int8.py" rebase "$dest/model.onnx" "$fp32/expected" "$dest/expected" 2>/dev/null
{
  echo "# Int8 (static QDQ, scope=$scope) vs candle fp32 on 160 random peptides (seed 7)."
  echo "# fidelity: each peptide alone at its own length. padding_sensitivity: same peptides"
  echo "# alone at full length, length-bucketed and mixed-length, vs alone at own length."
  "$py" "$tools/foundation_int8.py" check "$dest/model.onnx" "$work/stress_candle" --max-moved 0.02 \
    2>/dev/null || echo "INT8_FAIL"
  echo "# Fixture length invariance (expected/)"
  "$py" "$tools/foundation_length_invariance.py" "$dest/model.onnx" "$dest/expected" 2>/dev/null \
    || echo "INT8_FAIL"
} | tee "$dest/PARITY.txt"
! grep -q INT8_FAIL "$dest/PARITY.txt" || { echo "int8 gate failed" >&2; exit 1; }

size=$(du -m "$dest/model.onnx" | cut -f1)
{
  sed -e "1s/.*/# $name/" "$fp32/README.md"
  cat <<EOF

## Int8 build

\`model.onnx\` here is a static int8 quantization (${size} MB) of the fp32 release
\`$(basename "$fp32")\`: int8 per-channel weights and calibrated int8 activations on the
MatMul/Gemm layers (scope \`$scope\`) except the few that read raw featurizer values, everything
else fp32. Inputs, outputs and the manifest are
identical to the fp32 release; it is a drop-in replacement. Activation scales are fixed, so a
peptide's prediction does not depend on its batch mates (padding to a longer batch can, rarely,
shift it by one int8 step; see below).

\`expected/\` holds this int8 model's own outputs (downstream parity tests check integration
exactly, with each peptide run at its own length as length-bucketing callers do). Its deviation
from the fp32 checkpoint, and how many peptides shift by one int8 step when padded to a longer
batch, are reported in \`PARITY.txt\`.
EOF
} >"$dest/README.md"

tar -C "$out" -czf "$out/$name.tar.gz" "$name"
(cd "$out" && sha256sum "$name.tar.gz" | tee "$name.tar.gz.sha256")
