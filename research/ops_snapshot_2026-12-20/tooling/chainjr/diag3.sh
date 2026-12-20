J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr; Q=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/cpuq
cat $J/roll_node.sh; echo ===; cat $J/roll_up.sh | head -20; echo ===; sed -n 1,60p $Q/plan2.py
squeue -j 3685198 -s -o "%.15i %.20j %.10T"
