Q=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/cpuq/tasks_gpu
head -1 $Q/04_SCR_KAJR_HERRC270SPL0K02M2_F_gpu.task | cut -c1-300
grep -n "perturb\|seed\|INIT=" $Q/04_SCR_KAJR_HERRC270SPL0K02M2_F_gpu.task | cut -c1-250
