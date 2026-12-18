#!/bin/bash -l
#SBATCH --job-name=distill-v013
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=200G
#SBATCH --time=2-00:00:00
#SBATCH --output=/nfs/research/juan/singj/foundation_acquisition_metadata_20261210/distill_v013/distill-%j.out
# Distil the released v0.1.3 Foundation model (final92_avg48_50) into a compact deployment student.
# Same corpus, holdouts, corruption, blind views and curriculum as the teacher run (54451065);
# the student is warm-started from the teacher's compatible tensors and trained on measured labels
# plus frozen-teacher RT/CCS/MS2 outputs.
#   ARM=l2 : 2 pair-interaction layers, 2 graph layers, 1/1/1 specialist blocks (prior "v3" shape)
#   ARM=l1 : 1 pair-interaction layer, 2 graph layers, 1/1/1 specialist blocks (fastest)
#   ARM=l2p<P>/l1p<P> : the same with a slim pair state of width P (pair transition 2P); the pair
#            stack dominates inference time. Mismatched pair tensors start from random init.
#   ARM=l2p<P>s : additionally halves the atom-graph width and every residue feed-forward.
#   MODE=smoke : 1 epoch x 64 batches; MODE=full : EPOCHS (default 40)
#   RESUME_RUN=<run dir(s) joined by +> resumes from the newest epoch checkpoint (chained links).
set -euo pipefail
W=/nfs/research/juan/singj/foundation_acquisition_metadata_20261210
T=$W/train
D=$W/distill_v013
COMMIT=${COMMIT:?}; MODE=${MODE:-smoke}; ARM=${ARM:-l2}; SEED=${SEED:-20261006}
EPOCHS=${EPOCHS:-40}; RESUME_RUN=${RESUME_RUN:-}
TAR=$D/redeem_src_$COMMIT.tar
# A `cargo vendor` tarball (redeem_src_<short>_vendored.tar, with .cargo/config.toml) builds offline.
VENDORED=$D/redeem_src_${COMMIT:0:7}_vendored.tar
TEACHER=$W/averaged/final92_avg48_50
SRC_CFG=$T/run_acq_short_54451065/foundation_train.json
CORPUS=$T/prepared_run_acq_51262141.yaml
RESUME_CKPT=; RESUME_EPOCH=
# Effective epoch limit (smoke runs train one epoch) for the resume gate below.
EPOCH_LIMIT=$EPOCHS; [ "$MODE" = smoke ] && EPOCH_LIMIT=1
if [ -n "$RESUME_RUN" ]; then
  IFS=+ read -r -a RUNS <<< "$RESUME_RUN"
  for r in "${RUNS[@]}"; do
    for c in "$r"/model/epoch_[0-9]*; do
      [[ ${c##*_} =~ ^[0-9]+$ ]] || continue
      # save_checkpoint renames metadata.yaml into place last (after the weights), so a
      # nonempty metadata.yaml marks a fully published checkpoint; `*.partial` is unfinished.
      [ ! -e "$c/model.safetensors.partial" ] && [ ! -e "$c/metadata.yaml.partial" ] || continue
      [ -s "$c/model.safetensors" ] && [ -s "$c/metadata.yaml" ] || continue
      if [ -z "$RESUME_CKPT" ] || [ "$((10#${c##*_}))" -gt "$((10#${RESUME_CKPT##*_}))" ]; then RESUME_CKPT=$c; fi
    done
  done
  test -n "$RESUME_CKPT" || { echo "BLOCKED: no epoch checkpoint in $RESUME_RUN"; exit 2; }
  RESUME_EPOCH=$((10#${RESUME_CKPT##*_}))
  if [ "$RESUME_EPOCH" -ge "$EPOCH_LIMIT" ]; then echo "CHAIN_DONE epoch=$RESUME_EPOCH"; set +e; exit 0; fi
  echo "RESUME from=$RESUME_CKPT epoch=$RESUME_EPOCH"
fi
ROOT=/nfs/research/juan/singj/foundation_model
SIF=$ROOT/containers/redeem-foundation_f2f-resume-f563ae37faf3.sif
echo "host=$(hostname) job=$SLURM_JOB_ID mode=$MODE arm=$ARM seed=$SEED commit=$COMMIT start=$(date -Is)"
[ -s "$VENDORED" ] || test "$(git get-tar-commit-id < "$TAR")" = "$COMMIT"
test -s "$TEACHER/model.safetensors"; test -s "$CORPUS"
# PREBUILT=<path> reuses an existing CUDA binary built from a tree identical to COMMIT.
B=${PREBUILT:-$D/redeem_${COMMIT:0:7}}
if [ ! -x "$B" ]; then
  S=$D/src_$SLURM_JOB_ID; O=$D/build_$SLURM_JOB_ID; mkdir -p "$S" "$O"
  if [ -s "$VENDORED" ]; then tar -xf "$VENDORED" -C "$S"; else tar -xf "$TAR" -C "$S"; fi
  module load rust/1.92.0 cuda/12.6.3
  export CARGO_HOME=/nfs/research/juan/singj/foundation_train_compat_pst_20261206/cargo_home
  if [ -s "$VENDORED" ]; then export CARGO_HOME=$D/cargo_home_targets CARGO_NET_OFFLINE=true; fi
  export CARGO_TARGET_DIR="$O/target" CARGO_INCREMENTAL=0 CUDA_COMPUTE_CAP=80
  export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
  (cd "$S" && cargo build --release --locked --bin redeem --features cuda) > "$O/build.log" 2>&1 || { tail -40 "$O/build.log"; exit 3; }
  cp "$CARGO_TARGET_DIR/release/redeem" "$B.$SLURM_JOB_ID"; chmod 0755 "$B.$SLURM_JOB_ID"; mv -f "$B.$SLURM_JOB_ID" "$B"
fi
echo "BUILD_PASS $(sha256sum "$B") $(date -Is)"
module load singularityce/4.1.0
RUN=$D/run_${ARM}${MS2TAG:-}_s${SEED}_${MODE}_$SLURM_JOB_ID; mkdir -p "$RUN"
python3 - "$SRC_CFG" "$RUN/foundation_train.json" "$RUN/model" "$CORPUS" "$TEACHER" "$MODE" "$ARM" "$SEED" "$EPOCHS" "$RESUME_CKPT" "$RESUME_EPOCH" <<'PY'
import copy, json, os, re, sys
src, dst, model, corpus, teacher, mode, arm, seed, epochs, resume_ckpt, resume_epoch = sys.argv[1:12]
c = json.load(open(src))
c["output_file"] = model
c["train_data"] = corpus
c["checkpoint_file"] = None
f = c["foundation"]
f.pop("resume_from_epoch", None)
teacher_model = copy.deepcopy(f["model"])
m = f["model"]
p = m["peptide"]
base, pair, slim = re.fullmatch(r"(l[12])(?:p(\d+))?(s?)", arm).groups()
p["transformer_layers"] = {"l2": 2, "l1": 1}[base]
if pair:
    p["pair_dim"] = int(pair)
    p["pair_ff_dim"] = 2 * int(pair)
if slim:
    p["graph_hidden_dim"] = p["graph_hidden_dim"] // 2
    p["transformer_ff_dim"] = p["transformer_ff_dim"] // 2
p["graph_layers"] = 2
# MS2-head ablation knobs: dropping either transformer stack is a measured ~10% forward
# speedup each (~20% for both) on l2p32s; keep only variants that hold MS2 cosine parity.
# Defaults reproduce the released 1/1 shape, so unset env == prior behavior.
ms2_ctx_layers = int(os.environ.get("MS2_CTX_LAYERS", "1"))
ms2_frag_layers = int(os.environ.get("MS2_FRAG_LAYERS", "1"))
m["specialists"].update(
    ms2_context_layers=ms2_ctx_layers,
    ms2_fragment_layers=ms2_frag_layers,
    mobility_layers=1,
)
m["inverse"].update(spectrum_layers=2, decoder_layers=2)
f["teacher_checkpoint"] = teacher
f["teacher_initialization_checkpoint"] = teacher
f["teacher_model"] = teacher_model
f["distillation"] = dict(rt_weight=0.25, ccs_weight=0.25, ms2_weight=0.25, inverse_token_weight=0.0)
f["seed"] = int(seed)
f["epochs"] = int(epochs)
f["save_epoch_checkpoints"] = True
f["telemetry"] = {}
if mode == "smoke":
    f.update(epochs=1, max_train_batches_per_epoch=64, max_validation_batches=16,
             inverse_evaluation_records=32, generation_evaluation_records=4, warmup_steps=8)
if resume_ckpt:
    c["checkpoint_file"] = resume_ckpt
    f["resume_from_epoch"] = int(resume_epoch)
print("DISTILL_CONFIG", json.dumps(dict(peptide={k: p[k] for k in ("transformer_layers", "graph_layers", "model_dim", "graph_hidden_dim", "transformer_ff_dim", "pair_dim", "pair_ff_dim") if k in p},
      specialists=m["specialists"], inverse=m["inverse"], distillation=f["distillation"], epochs=f["epochs"], seed=f["seed"])))
json.dump(c, open(dst, "w"), indent=2)
PY
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
rc=0
/usr/bin/time -v -o "$RUN/train.time.txt" singularity exec --nv --bind "$ROOT:$ROOT,/gpfs/research/juan/singj/foundation_model:/gpfs/research/juan/singj/foundation_model,$W:$W,$B:/opt/redeem/bin/redeem:ro" "$SIF" \
  /opt/redeem/bin/redeem properties train "$RUN/foundation_train.json" > "$RUN/train.log" 2>&1 || rc=$?
echo "TRAIN_RC=$rc $(date -Is)"
grep -m2 "foundation_teacher_initialization" "$RUN/train.log" || true
set +e
exit $rc
