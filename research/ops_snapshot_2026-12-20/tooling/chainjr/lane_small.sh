J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr
cat > $J/small_lane.sh <<'EOT'
#!/bin/bash
. /work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr/roll.sh
lane 0
EOT
chmod +x $J/small_lane.sh
nohup srun --jobid=3685198 --overlap -N1 -n1 bash $J/small_lane.sh > $J/small_lane.o3685198 2>&1 < /dev/null &
sleep 40; tail -n 3 $J/roll.log | cut -c1-200; cat $J/small_lane.o3685198 | tail -n 5
