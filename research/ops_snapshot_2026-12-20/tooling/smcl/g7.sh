B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; Q=$B/runs/cpuq/tasks_gpu
grep -n "SPL0K02\|RUNDIR=" $Q/04_SCR_KAJR_HERRC270SPL0K02_F_gpu.task | cut -c1-220
grep -n "order_extra\|done/" $B/runs/jr/roll.sh | head -8
