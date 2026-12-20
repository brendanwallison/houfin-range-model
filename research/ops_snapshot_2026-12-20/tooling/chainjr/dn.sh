Q=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/cpuq; S=/scratch/07980/bwa386/houfin_cpuq/SCR
ls -la --time-style=+%m-%d_%H:%M $Q/done/ | grep KAJR
ls $S/04_SCR_KAJR_MIX_F_gpu $S/04_SCR_KAJR_BOTH_F_gpu
grep -n "SC=\|Fd\|^RUNDIR\|^INIT" $Q/tasks_gpu/04_SCR_KAJR_MIX_HO_gpu.task $Q/tasks_gpu/04_SCR_KAJR_BOTH_HO_gpu.task | cut -c1-250
grep -n "final_best" /work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr/roll.sh
