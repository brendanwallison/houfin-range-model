SC=/scratch/07980/bwa386/houfin_cpuq/SCR
Q=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/cpuq
for r in AMP5_F MIX82_F; do echo "== $r"; f=$(ls $SC/04_SCR_KAJR_${r}_gpu/seg*.log | grep -v "^$" | tail -1); grep -a '"iteration"' $f | tail -1 | grep -oE '"(iteration|objective|grad_l2|grad_max)": [0-9.e+-]+' | tr '\n' ' '; echo; grep -aE "TOTAL ITER|CONVERG|STOP" $f | tail -2; done
grep -hE "EXTRA|MIX|END_|1982|1992" $Q/done/04_SCR_KAJR_MIX82_F_gpu.task $Q/tasks_gpu/04_SCR_KAJR_MIX82_F_gpu.task 2>/dev/null | head
