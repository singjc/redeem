#!/bin/bash
# Round 2 training, discovery evals, and separation audits.
# Run from the Codon work directory with a pinned source and binary dir:
#   DQ_SOURCE=experiments/<sha>/src DQ_BIN_DIR=experiments/<sha>/bin bash <script> <build-job|none>
set -euo pipefail
: "${DQ_SOURCE:?}" "${DQ_BIN_DIR:?}"
export DQ_SOURCE DQ_BIN_DIR
cd /nfs/research/juan/singj/dquartic
build=$1
dep=(); [ "$build" != none ] && dep=(--dependency="afterok:$build")
s=$DQ_SOURCE/redeem-dquartic/scripts
sub() { local j; j=$(sbatch --parsable --mem=128G "$@"); echo "${j%%;*}"; }

R=runs/search_discovery_pxd046285_w8_nolibneg_long_feat_pseudo
plain=runs/search_joint_60235673_steps_1
narrow=runs/search_joint_62418315_step1
chains=${CHAINS:-"A B C"}

for chain in $chains; do
  case "$chain" in
    A)
      t=$(sub "${dep[@]}" --time=2-00:00:00 --job-name=dq-r2-wide \
        "$s/codon_train_joint.sbatch" --epochs 4 --epoch-steps 20000 --batch 16 \
        --lr 1e-3 --mix-prob 0.5 --narrow-target 0.8 --wide-joint --wide-frac 0.5)
      e=$(sbatch --parsable --dependency="afterany:$t" --job-name=dq-r2-wide-eval \
        "$s/codon_joint_eval.sbatch" "$t" step1 --steps 1); e=${e%%;*}
      a=$(sbatch --parsable --dependency="afterany:$e" --job-name=dq-r2-wide-audit \
        --time=3:00:00 --mem=96G -c 2 -o logs/sepaudit.%j.out \
        --wrap="venv/bin/python analysis/separation_audit.py analysis/sepaudit_A raw=$R:raw.parquet sq=$R plain=$plain narrow=$narrow a=runs/search_joint_${t}_step1")
      a=${a%%;*}
      echo "A train $t eval $e audit $a"
      ;;
    B)
      ft=(--batch 16 --lr 3e-4 --mix-prob 0.5 --source-diffusion --narrow-target 0.8)
      t=$(sub "${dep[@]}" --time=2-00:00:00 --job-name=dq-r2-diff \
        "$s/codon_train_joint.sbatch" --epochs 1 "${ft[@]}" \
        --init runs/train_joint_62418315/best.safetensors)
      best=runs/train_joint_$t/best.safetensors
      sw0=$(sub --dependency="afterany:$t" --time=12:00:00 --job-name=dq-r2-diff-sweep-eta0 \
        "$s/codon_train_joint.sbatch" --epochs 0 "${ft[@]}" --eta 0 \
        --init "$best" --sweep-steps 1,8,32 --sweep-teacher 0.05,0.2,1,5,20)
      sw1=$(sub --dependency="afterany:$t" --time=12:00:00 --job-name=dq-r2-diff-sweep-eta1 \
        "$s/codon_train_joint.sbatch" --epochs 0 "${ft[@]}" --eta 1 \
        --init "$best" --sweep-steps 1,8,32)
      e1=$(sbatch --parsable --dependency="afterany:$t" --job-name=dq-r2-diff-eval1 \
        "$s/codon_joint_eval.sbatch" "$t" step1 --steps 1)
      e8=$(sbatch --parsable --dependency="afterany:$t" --job-name=dq-r2-diff-eval8 \
        "$s/codon_joint_eval.sbatch" "$t" step8 --steps 8); e1=${e1%%;*}; e8=${e8%%;*}
      a=$(sbatch --parsable --dependency="afterany:$e1:$e8" --job-name=dq-r2-diff-audit \
        --time=3:00:00 --mem=96G -c 2 -o logs/sepaudit.%j.out \
        --wrap="venv/bin/python analysis/separation_audit.py analysis/sepaudit_B raw=$R:raw.parquet sq=$R plain=$plain narrow=$narrow b1=runs/search_joint_${t}_step1 b8=runs/search_joint_${t}_step8")
      a=${a%%;*}
      echo "B train $t sweep-eta0 $sw0 sweep-eta1 $sw1 eval1 $e1 eval8 $e8 audit $a"
      ;;
    C)
      t=$(sub "${dep[@]}" --time=1-06:00:00 --job-name=dq-r2-sqrecipe \
        "$s/codon_train_joint.sbatch" --epochs 1 --batch 16 --lr 3e-4 \
        --mix-prob 0.5 --narrow-target 0.8 --narrow-all --narrow-unassigned \
        --init runs/train_joint_59546507/best.safetensors)
      e=$(sbatch --parsable --dependency="afterany:$t" --job-name=dq-r2-sqrecipe-eval \
        "$s/codon_joint_eval.sbatch" "$t" step1 --steps 1); e=${e%%;*}
      a=$(sbatch --parsable --dependency="afterany:$e" --job-name=dq-r2-sqrecipe-audit \
        --time=3:00:00 --mem=96G -c 2 -o logs/sepaudit.%j.out \
        --wrap="venv/bin/python analysis/separation_audit.py analysis/sepaudit_C raw=$R:raw.parquet sq=$R plain=$plain narrow=$narrow c=runs/search_joint_${t}_step1")
      a=${a%%;*}
      echo "C train $t eval $e audit $a"
      ;;
    D)
      t=$(sub "${dep[@]}" --time=2-00:00:00 --job-name=dq-r3-widesq \
        "$s/codon_train_joint.sbatch" --epochs 4 --epoch-steps 20000 --batch 16 \
        --lr 1e-3 --mix-prob 0.5 --narrow-target 0.8 --wide-joint --wide-frac 0.5 \
        --narrow-all --narrow-unassigned)
      e=$(sbatch --parsable --dependency="afterany:$t" --job-name=dq-r3-widesq-eval \
        "$s/codon_joint_eval.sbatch" "$t" step1 --steps 1); e=${e%%;*}
      a=$(sbatch --parsable --dependency="afterany:$e" --job-name=dq-r3-widesq-audit \
        --time=3:00:00 --mem=96G -c 2 -o logs/sepaudit.%j.out \
        --wrap="venv/bin/python analysis/separation_audit.py analysis/sepaudit_D raw=$R:raw.parquet sq=$R plain=$plain narrow=$narrow a=runs/search_joint_62885486_step1 d=runs/search_joint_${t}_step1")
      a=${a%%;*}
      echo "D train $t eval $e audit $a"
      ;;
    E)
      # Unassigned-loss weight sweep: 20k-step fine-tunes of D; weight 1 is the matched control.
      ev=(); names=()
      for uw in ${UN_WEIGHTS:-1 0.3 0.1}; do
        n=${uw/./}
        t=$(sub "${dep[@]}" --time=1-00:00:00 --job-name=dq-r4-unw$n \
          "$s/codon_train_joint.sbatch" --epochs 1 --epoch-steps 20000 --batch 16 \
          --lr 3e-4 --mix-prob 0.5 --narrow-target 0.8 --wide-joint --wide-frac 0.5 \
          --narrow-all --narrow-unassigned --unassigned-weight "$uw" \
          --init runs/train_joint_63383312/best.safetensors)
        e=$(sbatch --parsable --dependency="afterany:$t" --job-name=dq-r4-unw$n-eval \
          "$s/codon_joint_eval.sbatch" "$t" step1 --steps 1); e=${e%%;*}
        ev+=("$e"); names+=("w$n=runs/search_joint_${t}_step1")
        echo "E weight $uw train $t eval $e"
      done
      a=$(sbatch --parsable --dependency="afterany:$(IFS=:; echo "${ev[*]}")" --job-name=dq-r4-unw-audit \
        --time=3:00:00 --mem=96G -c 2 -o logs/sepaudit.%j.out \
        --wrap="venv/bin/python analysis/separation_audit.py analysis/sepaudit_E raw=$R:raw.parquet sq=$R narrow=$narrow d=runs/search_joint_63383312_step1 ${names[*]}")
      echo "E audit ${a%%;*}"
      ;;
    *)
      echo "unknown chain: $chain" >&2
      exit 2
      ;;
  esac
done
