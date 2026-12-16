#!/bin/bash -l
#SBATCH --job-name=distill-post
#SBATCH --partition=standard
#SBATCH --cpus-per-task=16
#SBATCH --mem=230G
#SBATCH --time=12:00:00
#SBATCH --output=/nfs/research/juan/singj/foundation_acquisition_metadata_20261210/distill_v013/post-%j.out
# After the v0.1.3 distillation runs finish: uniform-average the last epochs of each student,
# apply the instrument-context fallback, then score teacher and students on the fixed F2 scorecard
# cohort used for the v0.1.3 release (job 54512438), with structured context ("full") and blind
# ("unknown"). Reuses prebuilt tools from the release pipeline.
#   RUNS="l2=<run_dir> l1=<run_dir>"  AVG_EPOCHS="38 39 40"
set -euo pipefail
W=/nfs/research/juan/singj/foundation_acquisition_metadata_20261210
T=$W/train
D=$W/distill_v013
RUNS=${RUNS:?}; AVG_EPOCHS=${AVG_EPOCHS:-38 39 40}
AVG=$T/foundation_average_e0f962d
FALLBACK=$T/foundation_context_fallback_a1dacfa
SCORE=$T/foundation_f2_scorecard_a1dacfa
TEACHER=$W/fallback/final92_avg48_50
O=$D/post_$SLURM_JOB_ID; mkdir -p "$O"
echo "host=$(hostname) job=$SLURM_JOB_ID runs=$RUNS epochs=$AVG_EPOCHS start=$(date -Is)"
SPECS=()
# Teacher rows already exist in train/score_54512438 (same binary, cohort and modes).
if [ "${INCLUDE_TEACHER:-0}" = 1 ]; then SPECS+=("teacher=$TEACHER"); fi
for spec in $RUNS; do
  arm=${spec%%=*}; run=${spec#*=}
  dirs=(); for e in $AVG_EPOCHS; do dirs+=("$run/model/epoch_$(printf %03d "$e")"); done
  avg=$O/avg_${arm}
  if [ ${#dirs[@]} -eq 1 ]; then avg=${dirs[0]}; else "$AVG" "$avg" "${dirs[@]}"; fi
  fb=$O/student_${arm}; "$FALLBACK" "$avg" "$fb"
  awk -F'\t' 'NR>1 && $4!=$6 && $2 !~ /^unknown/ {n++} END {print "remapped_named_contexts=" n+0}' "$fb/context_fallback.tsv"
  sha256sum "$fb/model.safetensors"
  SPECS+=("student_${arm}=$fb")
done
echo "POST_AVG_FALLBACK_PASS $(date -Is)"
ROOT=/nfs/research/juan/singj/foundation_model/experiments
RUN_YAML=$ROOT/expanded_v4_prep_20261204/rt_import_full_49176766/prepared/prepared_run.yaml
RUN_SHA=4e112ffe0e44db6ec7385ddacb82cbdc3a9361a01e306f0e00a5dabaf2a31833
CORPUS_FNV=fnv1a64:25e746f44dd988dd; BENCH_FNV=fnv1a64:2365904543c34cdc
COHORT=$W/score_50879311_copy/cohort.tsv
export F2_ACQ_CONTEXT=$W/export_51262141 F2_CONTEXT_ABLATION=full,unknown
export F2_STRATIFY=family F2_REMAP_INSTRUMENTS=1 F2_TIMING=1
"$SCORE" --self-test
F2_META_OUT=$O/meta.tsv /usr/bin/time -v "$SCORE" score "$RUN_YAML" "$RUN_SHA" "$CORPUS_FNV" "$BENCH_FNV" "$COHORT" "${SPECS[@]}" \
  > "$O/scores.tsv" 2> "$O/score.stderr"
grep -q '^#F2_SCORECARD_SCORE=COMPLETE$' "$O/scores.tsv"
echo "POST_SCORE_PASS out=$O end=$(date -Is)"
set +e
exit 0
