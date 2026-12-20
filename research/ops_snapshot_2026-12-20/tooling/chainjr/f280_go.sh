J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr
setsid nohup srun -p gpu-a100 -A DEB23008 --jobid=3677985 --overlap -t 6:05:00 -N1 -n1 bash $J/f280_node.sh > $J/f280_node.out 2>&1 < /dev/null &
sleep 40; tail -2 $J/chain.log </dev/null
