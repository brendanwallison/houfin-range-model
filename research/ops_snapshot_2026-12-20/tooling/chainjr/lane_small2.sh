J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr
setsid nohup srun -p gpu-a100-small -A DEB23008 --jobid=3685198 --overlap -t 5:40:00 -N1 -n1 bash $J/small_lane.sh > $J/small_lane.o3685198 2>&1 < /dev/null &
sleep 60; grep 3685198 $J/roll.log | tail -n 3 | cut -c1-220; tail -n 5 $J/small_lane.o3685198; ps -u bwa386 -o pid,args | grep -v grep | grep -E "srun|chain" | head; tail -n 5 $J/chain.log | cut -c1-200
