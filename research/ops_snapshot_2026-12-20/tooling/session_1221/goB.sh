J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr; Q=${J%/jr}/cpuq/tasks_gpu; p=04_SCR_KAJR_
cp $J/staged/${p}4FNB_F_gpu.task $Q/; sed -i '1s/^4FNA_F /4FNA_F 4FNB_F /' $J/order_extra; head -1 $J/order_extra | cut -c1-60; tail -2 $J/roll.log | cut -c1-150
