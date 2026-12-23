#!/usr/bin/env bash
# Build a deployable Foundation ONNX release asset from a candle checkpoint and verify it.
#
# Usage: package_release.sh <checkpoint_dir> <out_dir> <asset_name> [extra README section file]
#
# Produces <out_dir>/<asset_name>/{model.onnx, manifest.json, instrument_contexts.tsv,
# expected/ (candle fixtures for downstream parity tests), PARITY.txt, README.md} and
# <out_dir>/<asset_name>.tar.gz with its sha256. Fails if ORT parity against candle or the
# dynamic-length invariance check fails.
#
# Env: CARGO_TARGET_DIR (release examples: foundation_export_onnx from redeem-foundation-onnx,
#      foundation_fixture_expected from redeem-foundation),
#      PYTHON (onnxruntime + numpy).
set -euo pipefail
ckpt=${1:?checkpoint dir}
out=${2:?out dir}
name=${3:?asset name}
extra=${4:-}
repo=$(cd "$(dirname "$0")/../.." && pwd)
target=${CARGO_TARGET_DIR:-$repo/target}
py=${PYTHON:-python3}
examples=$target/release/examples
dest=$out/$name

for bin in foundation_export_onnx foundation_fixture_expected; do
  [[ -x $examples/$bin ]] || {
    pkg=redeem-foundation; [[ $bin == foundation_export_onnx ]] && pkg=redeem-foundation-onnx
    echo "missing $examples/$bin: cargo build --release -p $pkg --example $bin" >&2
    exit 1
  }
done
[[ ! -e $dest ]] || { echo "$dest exists" >&2; exit 1; }
mkdir -p "$dest"

"$examples/foundation_export_onnx" "$ckpt" "$dest"
"$examples/foundation_fixture_expected" "$ckpt" \
  "$repo/redeem-foundation-featurizer/fixtures/cases.tsv" "$dest/expected" >/dev/null
# Stress cases (160 random peptides, lengths 2..max) stay outside the asset.
stress=$(mktemp -d)
trap 'rm -rf "$stress"' EXIT
vocab=$("$py" -c 'import json, sys; print(json.load(open(sys.argv[1]))["instrument_vocabulary_size"])' \
  "$dest/manifest.json")
"$py" "$repo/scripts/foundation_onnx/foundation_stress_cases.py" "$stress/cases.tsv" --vocab "$vocab"
"$examples/foundation_fixture_expected" "$ckpt" "$stress/cases.tsv" "$stress/expected" >/dev/null

{
  echo "# ORT parity vs candle (seq 64 fixtures)"
  { "$py" "$repo/scripts/foundation_onnx/ort_bench.py" "$dest/model.onnx" "$dest/expected" \
      --batches 1 --reps 1 --tol 1e-4 2>/dev/null || echo "PARITY_FAIL"; } | grep -E "parity|PARITY_FAIL"
  echo "# Dynamic-length invariance"
  "$py" "$repo/scripts/foundation_onnx/foundation_length_invariance.py" "$dest/model.onnx" \
    "$dest/expected" 2>/dev/null || echo "PARITY_FAIL"
  echo "# Stress parity: random peptides, length-bucketed batches padded to batch max"
  "$py" "$repo/scripts/foundation_onnx/foundation_stress_parity.py" "$dest/model.onnx" \
    "$stress/expected" 2>/dev/null || echo "STRESS_FAIL"
} | tee "$dest/PARITY.txt"
# Gate: each validator enforces 1e-4 on full-precision values through its exit status; the
# rounded numbers in PARITY.txt are only the report.
! grep -q STRESS_FAIL "$dest/PARITY.txt" || { echo "stress parity failed" >&2; exit 1; }
! grep -q PARITY_FAIL "$dest/PARITY.txt" || { echo "parity gate failed" >&2; exit 1; }
grep -q "parity ok" "$dest/PARITY.txt" || { echo "parity gate: no ORT parity result" >&2; exit 1; }
echo "parity gate ok"

size=$(du -m "$dest/model.onnx" | cut -f1)
{
  cat <<EOF
# $name

Deployable ONNX export of the ReDeeM Foundation checkpoint \`$(basename "$ckpt")\`.
One forward call predicts **RT, CCS and MS2 together** for a batch of peptides.

## Files

| File | Description |
|---|---|
| \`model.onnx\` | Forward graph (${size} MB, opset from candle-onnx-export). |
| \`manifest.json\` | Input/output names, target normalization, \`dynamic_sequence_length\`, \`max_sequence_length\`. |
| \`instrument_contexts.tsv\` | \`instrument_id<TAB>key\` for the optional structured acquisition context. |
| \`expected/\` | Candle reference inputs/outputs for the fixture cases (downstream parity tests). |
| \`PARITY.txt\` | ORT-vs-candle parity and dynamic-length invariance at packaging time. |

## Contract

- 13 inputs (\`atom_features [B,L,24,12]\`, \`adjacency [B,L,24,24]\`, \`atom_mask [B,L,24]\`,
  \`residue_ids [B,L]\`, \`residue_mask [B,L]\`, and per-peptide \`charge\`, \`precursor_mz\`, \`nce\`,
  \`instrument_ids\` with their \`*_present\` flags) produced by \`redeem-foundation-featurizer\`.
- \`L\` is dynamic: pad each batch to its longest peptide (up to \`max_sequence_length\`).
  Bucketing peptides by length is the main speed lever.
- Outputs: \`rt [B,1]\`, \`ccs [B,1]\` (train-standardized: multiply by \`standard_deviation\` and add
  \`mean\` from \`manifest.json\`), \`ms2 [B,L-1,8]\` per cleavage: b+, b++, y+, y++, b-H2O, y-H2O, b-NH3, y-NH3.
- Instrument context is optional. Unknown or untrained contexts resolve to unknown inside the
  graph, matching native \`FoundationModel::predict\`.

## Consumers

- OpenMS: \`FoundationAnnotator -model model.onnx -model_metadata manifest.json\`, optional
  \`-instrument_contexts instrument_contexts.tsv -instrument_context <key>\`.
- Andes: \`onnx-infer\` \`Foundation\` loads \`manifest.json\` directly.
EOF
  if [[ -n $extra ]]; then echo; cat "$extra"; fi
} >"$dest/README.md"

tar -C "$out" -czf "$out/$name.tar.gz" "$name"
(cd "$out" && sha256sum "$name.tar.gz" | tee "$name.tar.gz.sha256")
