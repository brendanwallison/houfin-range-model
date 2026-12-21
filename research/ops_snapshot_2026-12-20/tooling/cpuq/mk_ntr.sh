#!/bin/bash
# 11-20: trust-region Newton (exact Hessian; --newton_tr) continuations of stalled REF fits, as tasks_gpu files only (not in the CPU pool).
# Stalls diagnosed as extreme stiffness (curvature ~8e9 along a random direction at EcoreUp_gpu), not a kink; L-BFGS overshoots.
Q=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/cpuq; M=/scratch/07980/bwa386/houfin_cpuq/MV
for v in EcoreUp EallUp_HO; do
  src=$Q/tasks/02_REF_$v.task; best=$(ls -td $M/02_REF_${v}_gpu/seg*/ | while read d; do [ -e $d/best_params.npz ] && { echo ${d}best_params.npz; break; }; done)
  sed -e "s#^RUNDIR=\"\(.*\)\"#RUNDIR=\"\1_ntr\"#" -e "s#^INIT=.*#INIT=\"$best\"#" -e "s#^MAXIT=.*#MAXIT=\"60\"#" \
      -e "s#^EXTRA=\"\(.*\)\"#EXTRA=\"\1 --newton_tr --newton_hbatch 8\"#" $src > $Q/tasks_gpu/02_REF_${v}_ntr.task
  echo "== 02_REF_${v}_ntr"; cat $Q/tasks_gpu/02_REF_${v}_ntr.task
done
