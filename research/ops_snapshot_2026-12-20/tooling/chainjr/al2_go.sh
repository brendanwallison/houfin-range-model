B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; J=$B/runs/jr
ls $B/runs/gpuq </dev/null | grep mvlock
setsid nohup srun -p gpu-a100 -A DEB23008 --jobid=3677985 --overlap -t 6:40:00 -N1 -n1 bash $J/al2_node.sh > $J/al2_node.out 2>&1 < /dev/null &
sleep 60; tail -2 $J/chain.log </dev/null; tail -3 $J/AL2.out </dev/null 2>/dev/null; cat $J/al2_node.out </dev/null
