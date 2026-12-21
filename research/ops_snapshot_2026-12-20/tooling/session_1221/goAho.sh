J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr; Q=${J%/jr}/cpuq/tasks_gpu
cp $J/staged/04_SCR_KAJR_4FNA_HO_gpu.task $Q/; cp $J/order_extra $J/order_extra.bak_1221u; sed -i '1s/^4FNA_F /4FNA_F 4FNA_HO /' $J/order_extra
for i in $(seq 15); do grep -q '4FNA_HO_gpu START' $J/roll.log && break; sleep 9; done; tail -1 $J/roll.log | cut -c1-330
