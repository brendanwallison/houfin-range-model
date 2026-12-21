J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr; Q=${J%/jr}/cpuq/tasks_gpu
ls -la /scratch/07980/bwa386/houfin_cpuq/SCR/LDRSW_start.npz || exit 1
cp $J/staged/04_SCR_KAJR_FINDWNS05SW_F_gpu.task $Q/; cp $J/order_extra $J/order_extra.bak_1221p; sed -i '1s/HERRC270K02VS0H25U_F /HERRC270K02VS0H25U_F FINDWNS05SW_F /' $J/order_extra
for i in $(seq 14); do grep -q 'FINDWNS05SW_F_gpu START' $J/roll.log && break; sleep 10; done; tail -3 $J/roll.log | cut -c1-170
