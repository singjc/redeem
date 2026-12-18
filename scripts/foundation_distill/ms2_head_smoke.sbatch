#!/bin/bash -l
#SBATCH --job-name=ms2-head-smoke
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=00:08:00
#SBATCH --output=/nfs/research/juan/singj/foundation_acquisition_metadata_20261210/distill_v013/ms2-head-smoke-%j.out
set -euo pipefail
ROOT=/nfs/research/juan/singj/foundation_model
SIF=$ROOT/containers/redeem-foundation_f2f-resume-f563ae37faf3.sif
B=${PREBUILT:?Set PREBUILT to the CUDA binary built from the experiment source revision}
RUN=${MS2_SMOKE_RUN:?Set MS2_SMOKE_RUN to a freshly prepared smoke directory}
test -x "$B"
echo "SMOKE_BINARY $(sha256sum "$B")"
module load singularityce/4.1.0
# QAT is not part of this experiment.
unset REDEEM_FAKE_QUANT
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
for arm in baseline ctx0 frag0 both0; do
  test ! -e "$RUN/$arm/model"
  echo "SMOKE_START arm=$arm $(date -Is)"
  # Two curriculum cycles (ten stage updates) and one validation batch per arm.
  # The table itself has 4093 transitions, not the original full corpus.
  timeout 100 singularity exec --nv \
    --bind "$ROOT:$ROOT,/gpfs/research/juan/singj/foundation_model:/gpfs/research/juan/singj/foundation_model,/nfs/research/juan/singj/foundation_acquisition_metadata_20261210:/nfs/research/juan/singj/foundation_acquisition_metadata_20261210,/gpfs/research/juan/singj/foundation_acquisition_metadata_20261210:/gpfs/research/juan/singj/foundation_acquisition_metadata_20261210,$B:/opt/redeem/bin/redeem:ro" \
    "$SIF" /opt/redeem/bin/redeem properties train "$RUN/$arm/foundation_train.json" \
    > "$RUN/$arm/train.log" 2>&1 || { rc=$?; tail -50 "$RUN/$arm/train.log"; echo "SMOKE_FAIL arm=$arm rc=$rc"; exit "$rc"; }
  test -s "$RUN/$arm/model/epoch_001/model.safetensors"
  test -s "$RUN/$arm/model/epoch_001/metadata.yaml"
  echo "SMOKE_PASS arm=$arm $(date -Is)"
done
