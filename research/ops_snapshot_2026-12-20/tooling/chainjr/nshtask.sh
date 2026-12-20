Q=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/cpuq; J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr
cat $Q/tasks_gpu/04_SCR_KAJR_NSH_F_gpu.task
echo ====; grep -n "^OV\|^INIT\|^RUNDIR\|^FIRST\|^MAXIT" $J/held_04_SCR_KAJR_NSH_HO_gpu.task
