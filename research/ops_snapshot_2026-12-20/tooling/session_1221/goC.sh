J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr; Q=${J%/jr}/cpuq/tasks_gpu; p=04_SCR_KAJR_
ls -l /scratch/07980/bwa386/houfin_cpuq/SCR/4FNC_start.npz || exit 1
cp $J/order_extra $J/order_extra.bak_1221v; cp $J/staged/${p}4FNC_F_gpu.task $Q/; grep -q '4FNC_F' $J/order_extra || sed -i '1s/4FNB_F /4FNB_F 4FNC_F /' $J/order_extra; head -1 $J/order_extra | cut -c1-80; tail -3 $J/roll.log | cut -c1-140
