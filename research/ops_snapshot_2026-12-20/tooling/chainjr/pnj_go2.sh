J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr
setsid nohup srun -p gpu-a100 -A DEB23008 --jobid=3677985 --overlap -t 9:30:00 -N1 -n1 bash $J/pnj_node.sh > $J/pnj_node.out 2>&1 < /dev/null &
sleep 90
cat $J/pnj_node.out </dev/null; tail -2 $J/chain.log </dev/null; ls /work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/gpuq </dev/null | grep mvlock_c304
srun -p gpu-a100 -A DEB23008 --jobid=3677985 --overlap -N1 -n1 nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader </dev/null 2>&1
