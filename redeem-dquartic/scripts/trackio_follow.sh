#!/bin/bash
# Keep the redeem-dquartic Trackio project current with every training run under runs/train_*.
# Run on a Codon login node:  nohup setsid bash trackio_follow.sh > logs/trackio_follow.log 2>&1 &
# View: the shared foundation Trackio dir (same dashboard / HF mirror), project redeem-dquartic:
#   TRACKIO_DIR=$T $V/trackio show --project redeem-dquartic
W=/nfs/research/juan/singj/dquartic
T=/nfs/research/juan/singj/foundation_trackio_20261209
export TRACKIO_DIR=${TRACKIO_DIR:-$T/trackio} MPLCONFIGDIR=$W/.mpl
cd "$W"
while :; do
  runs=$(ls -d runs/train_* 2>/dev/null)
  [ -n "$runs" ] && "$T/venv/bin/python" redeem/redeem-dquartic/scripts/dquartic_trackio_sync.py $runs 2>&1 \
    | grep -vE 'network filesystem|^\* (Run finished|Resumed|Created|Trackio|View|or by)|trackio show'
  sleep "${INTERVAL:-60}"
done
