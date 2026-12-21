#!/bin/bash
# reorder_1112.sh (coordinator 11-12 ~19:00): current work first; defer the older lever/candidate groups (08, 10, 12, 13, 20).
# GPU workers take runs/gpuq/pending in name order; CPU lanes take runs/cpuq/tasks in name order; gpu_refill stages from tasks/.
Q=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/cpuq; G=$Q/../gpuq
mkdir -p $Q/tasks_deferred $G/deferred
LOG=$Q/deferred_1112.txt; echo "# deferred $(date '+%F %T') (coordinator 11-12: superseded by learned continental kernels, departure rule, DESK seed noise)" >> $LOG
# 1) priority: rename pending scripts of current work to the a_ prefix (sorts first)
for f in $G/pending/*.sh; do b=$(basename $f); t=${b#?_}
  case $t in 02_DEP_*|02_LK*|*LEARNK*|02_NUCAL_*|05_RPk_A_com_*|05_RP_A_com*|03_JF*|fc_06_*)
    [ "${b:0:2}" = a_ ] || { mv $f $G/pending/a_$t && echo "prio $t"; };;
  esac
done
# 2) defer: pending GPU scripts and unclaimed, unfinished task files of groups 08, 10, 12, 13, 20
for f in $G/pending/*.sh; do b=$(basename $f); t=${b#?_}; t=${t%.sh}
  case $t in 08_*|10_*|12_*|13_*|20_*) mv $f $G/deferred/$b && echo "defer-gpu $t";; esac
done
for d in tasks tasks_gpu; do for f in $Q/$d/*.task; do [ -e "$f" ] || continue; t=$(basename $f .task)
  case $t in 08_*|10_*|12_*|13_*|20_*)
    [ -e $Q/done/$t ] && continue; [ -e $Q/claims/$t ] && { echo "running(cpu) $t kept"; continue; }; [ -e $Q/claims_gpu/$t ] && { echo "running(gpu) $t kept"; continue; }
    mv $f $Q/tasks_deferred/$t.task.from_$d && echo "$t ($d)" >> $LOG && echo "defer-task $t ($d)";;
  esac
done; done
echo "== pending order now (first 15)"; ls $G/pending | sort | head -15; echo "pending total $(ls $G/pending | wc -l); deferred tasks $(ls $Q/tasks_deferred | wc -l)"
