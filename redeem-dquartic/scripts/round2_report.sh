#!/bin/bash
# Print round-2 results next to the reference runs.
# Run from the Codon work directory. Job ids default to the round-2 submission.
cd /nfs/research/juan/singj/dquartic
A=${A:-62885486} B=${B:-62885035} C=${C:-62885041}
SW0=${SW0:-62885036} SW1=${SW1:-62885037}
AUD=${AUD:-"62885488 62885040 62885043"}

show() { [ -f "$2" ] && { echo "== $1 ($2)"; cat "$2"; } || echo "== $1: missing $2"; }

show "plain" runs/search_joint_60235673_steps_1/discovery.tsv
show "narrow 62418315" runs/search_joint_62418315_step1/discovery.tsv
show "A wide scratch" runs/search_joint_${A}_step1/discovery.tsv
show "B diffusion 1 step" runs/search_joint_${B}_step1/discovery.tsv
show "B diffusion 8 steps" runs/search_joint_${B}_step8/discovery.tsv
show "C sq recipe" runs/search_joint_${C}_step1/discovery.tsv
for j in $A $B $C; do show "val metrics $j" runs/train_joint_$j/metrics.tsv; done
show "B sweep eta0" runs/train_joint_$SW0/sweep.tsv
show "B teacher eta0" runs/train_joint_$SW0/teacher.tsv
show "B sweep eta1" runs/train_joint_$SW1/sweep.tsv
for j in $AUD; do echo "== audit log $j"; tail -25 logs/sepaudit.$j.out 2>/dev/null || echo missing; done
