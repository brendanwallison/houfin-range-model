B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; J=$B/runs/jr
sed -i '2s/(lock 1)/(lock 2)/' $J/alf_node.sh
setsid nohup srun -p gpu-a100 -A DEB23008 --jobid=3677985 --overlap -t 6:15:00 -N1 -n1 bash $J/alf_node.sh > $J/alf_node.out 2>&1 < /dev/null &
sleep 50; tail -2 $J/chain.log </dev/null; tail -2 $J/ALF.out </dev/null 2>/dev/null
