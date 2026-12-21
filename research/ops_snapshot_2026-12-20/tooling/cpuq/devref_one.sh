#!/bin/bash
# devref_one.sh TASK GPU : run one reference task as a _gpu copy on GPU index GPU of the current node (continues from the CPU copy's latest best).
B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; Q=$B/runs/cpuq; t=$1; i=$2
src=$Q/tasks/$t.task; [ -e $src ] || { echo "no $src"; exit 1; }
R=$(grep ^RUNDIR= $src | cut -d'"' -f2)
init=$(ls -td $R/seg*/ 2>/dev/null | while read d; do [ -e $d/best_params.npz ] && { echo $d/best_params.npz; break; }; done)
[ -z "$init" ] && init=$(grep ^INIT= $src | cut -d'"' -f2)
sed -e "s#^RUNDIR=\"\(.*\)\"#RUNDIR=\"\1_gpu\"#" -e "s#^INIT=.*#INIT=\"$init\"#" $src > $Q/tasks_gpu/${t}_gpu.task
echo "$(date +%T) devref $t -> GPU $i init $init" >> $Q/logs/lanes.log
CUDA_VISIBLE_DEVICES=$i XLA_PYTHON_CLIENT_MEM_FRACTION=.85 timeout ${TLEFT:-6600} bash $Q/gpu_task_devref.sh ${t}_gpu > $Q/logs/devref_${t}.log 2>&1
