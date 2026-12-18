#!/bin/bash -l
#SBATCH --job-name=ms2-head-pilot
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=00:07:00
#SBATCH --output=/nfs/research/juan/singj/foundation_acquisition_metadata_20261210/distill_v013/ms2-head-pilot-%j.out
# Bounded recovery pilot, never a production retraining campaign.
set -euo pipefail
ROOT=/nfs/research/juan/singj/foundation_model
SIF=$ROOT/containers/redeem-foundation_f2f-resume-f563ae37faf3.sif
B=${PREBUILT:?Set PREBUILT to the recorded CUDA binary}
RUN=${MS2_PILOT_RUN:?Set MS2_PILOT_RUN to a fresh historical-TRAIN-only pilot directory}
test -x "$B"
test -s "$RUN/pilot_plan.json"
echo "PILOT_BINARY $(sha256sum "$B")"
module load singularityce/4.1.0
unset REDEEM_FAKE_QUANT
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
for arm in baseline ctx0; do
  test ! -e "$RUN/$arm/model"
  echo "PILOT_START arm=$arm $(date -Is)"
  timeout --signal=TERM --kill-after=10 180 singularity exec --nv \
    --bind "$ROOT:$ROOT,/gpfs/research/juan/singj/foundation_model:/gpfs/research/juan/singj/foundation_model,/nfs/research/juan/singj/foundation_acquisition_metadata_20261210:/nfs/research/juan/singj/foundation_acquisition_metadata_20261210,/gpfs/research/juan/singj/foundation_acquisition_metadata_20261210:/gpfs/research/juan/singj/foundation_acquisition_metadata_20261210,$B:/opt/redeem/bin/redeem:ro" \
    "$SIF" /opt/redeem/bin/redeem properties train "$RUN/$arm/foundation_train.json" \
    > "$RUN/$arm/train.log" 2>&1 || { rc=$?; tail -45 "$RUN/$arm/train.log"; echo "PILOT_FAIL arm=$arm rc=$rc"; exit "$rc"; }
  test -s "$RUN/$arm/model/epoch_001/model.safetensors"
  test -s "$RUN/$arm/model/epoch_001/metadata.yaml"
  echo "PILOT_PASS arm=$arm $(date -Is)" | tee -a "$RUN/$arm/train.log"
done
