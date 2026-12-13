#!/bin/bash
# Keep the redeem-tracescore Trackio project current with every training run under train/runs/.
# Run on a Codon login node as the owner of the Trackio dir:
#   nohup setsid bash trackio_follow.sh > $F/follow_tracescore.log 2>&1 &
# View: the shared foundation Trackio dir (same dashboard / HF mirror), project redeem-tracescore:
#   TRACKIO_DIR=$F/trackio $F/venv/bin/trackio show --project redeem-tracescore
T=${T:-/nfs/research/juan/singj/opendia/tracemodel-20261212}
F=/nfs/research/juan/singj/foundation_trackio_20261209
export TRACKIO_DIR=${TRACKIO_DIR:-$F/trackio} MPLCONFIGDIR=${MPLCONFIGDIR:-/tmp/mpl-$(id -u)}
SYNC=$(dirname "$(readlink -f "$0")")/tracescore_trackio_sync.py
while :; do
  # A run directory is a training run once train_config.json exists.
  runs=$(ls -d "$T"/train/runs/*/ 2>/dev/null | while read -r d; do [ -e "$d/train_config.json" ] && echo "${d%/}"; done)
  [ -n "$runs" ] && "$F/venv/bin/python" "$SYNC" $runs 2>&1 \
    | grep -vE 'network filesystem|^\* (Run finished|Resumed|Created|Trackio|View|or by)|trackio show'
  sleep "${INTERVAL:-60}"
done
