#!/bin/bash
# single-change refit tasks on the corrected base (ledger 694): mk_single_tasks.sh NAME "ENV_ADDITIONS"  -> 04_SCR_KA_<NAME>_{F,HO}_gpu.task
set -euo pipefail
B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; T=$B/runs/cpuq/tasks_gpu; S=/scratch/07980/bwa386/houfin_cpuq/SCR
NAME=$1; ADD=$2
for v in F HO; do
  src=$T/04_SCR_KA_${v}_gpu.task; dst=$T/04_SCR_KA_${NAME}_${v}_gpu.task
  sed -e "s|code_refit1202scrresddlg_cand2|code_cand3|g" \
      -e "s|^INIT=.*|INIT=\"$S/04_SCR_KA_${v}_gpu/seg1/best_params.npz\"|" \
      -e "s|^RUNDIR=.*|RUNDIR=\"$S/04_SCR_KA_${NAME}_${v}_gpu\"|" \
      -e "s|^export CODE=\(.*\)$|export CODE=\1 $ADD|" \
      -e "1s|^|# 12-09 single change $NAME on the corrected base (ledger 694/699): code_cand3 + $ADD; warm start from the corrected-base $v MAP\n|" $src > $dst
  grep -c "code_cand3" $dst; grep -E '^(INIT|RUNDIR)=' $dst; grep -o "$ADD" $dst | head -1
done
