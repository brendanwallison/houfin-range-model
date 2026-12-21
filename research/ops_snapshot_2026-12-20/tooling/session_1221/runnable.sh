J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr; Q=${J%/jr}/cpuq
for x in $(cat $J/order_extra); do t=04_SCR_KAJR_${x}_gpu; [ -e $Q/tasks_gpu/$t.task ] && [ ! -e $Q/done/$t ] && echo "RUNNABLE $x dep=[$(cat $J/dep_$x 2>/dev/null)] failed=$(ls $J | grep -c "failed_.*$x")"; done; sed -n 1,30p $J/roll.sh | cut -c1-220
nvidia=$(ssh -n c301-004 nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader 2>/dev/null); echo $nvidia
