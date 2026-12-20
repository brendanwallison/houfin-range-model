Q=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/cpuq
grep -h '^INIT=\|^RUNDIR=\|^MAXIT=\|^SEG' $Q/tasks_gpu/04_SCR_KAJR_F280_HO_gpu.task $Q/tasks_gpu/04_SCR_KAJR_F_gpu.task
ls /scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_F_gpu/ | head
ls $Q/*.sh $Q/bin 2>/dev/null | head -30
grep -l "final_best_params" $Q/*.sh 2>/dev/null | head
