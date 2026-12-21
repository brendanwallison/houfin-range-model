J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr; Q=${J%/jr}/cpuq/tasks_gpu
mv $J/staged/04_SCR_KAJR_4FNDO_F_gpu.task $Q/ && cp $J/order_extra $J/order_extra.bak_1221ad && sed -i '1s/4FNT20_F 4FNT37_F/4FNT20_F 4FNDO_F 4FNT37_F/' $J/order_extra; head -1 $J/order_extra; tail -3 $J/roll.log | cut -c1-150
squeue -u $USER -o '%i %j %T %S' | grep -E 'smc|claude'; ssh -n c301-004 nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader; tail -c 250 /scratch/07980/bwa386/houfin_vi/runs/4fnc_prep/run.log
