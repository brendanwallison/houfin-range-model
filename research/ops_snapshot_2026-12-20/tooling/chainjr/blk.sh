Q=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/cpuq; J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr
mv $Q/tasks_gpu/04_SCR_KAJR_AMP5_HO_gpu.task $J/held_04_SCR_KAJR_AMP5_HO_gpu.task && echo held; tail -4 $J/roll.log | cut -c1-200
grep -l "precond_stiff\|perturb" $Q/tasks_gpu/*.task 2>/dev/null | head; grep -h "^EXTRA" $Q/tasks_gpu/04_SCR_KAJR_AMP5_F_gpu.task | cut -c1-400
