#!/bin/bash
# runs ON c304-001 inside job 3677985: pinned-native-juvenile-leaving refit on GPU 1 (lock 1), logs to chain.log
. /work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr/jr_env.sh
G=$B/runs/gpuq; me=$(hostname -s); export SLURM_JOB_ID=3677985
mkdir $G/mvlock_${me}_1 2>/dev/null || { jlog "PNJ: GPU1 lock busy, not started"; exit 1; }
echo "pnj 3677985 $(date +%s)" > $G/mvlock_${me}_1/who
jlog "PNJ start (native juvenile leaving pinned .334) on GPU1"
CUDA_VISIBLE_DEVICES=1 bash $Q/gpu_task_j.sh 04_SCR_KAJR_PNJ_F_gpu > $JR/PNJ.out 2>&1; r=$?
rm -rf $G/mvlock_${me}_1
jlog "PNJ end rc $r $(python3 $Q/plan2.py $S/04_SCR_KAJR_PNJ_F_gpu 1500 $F_BEST)"
