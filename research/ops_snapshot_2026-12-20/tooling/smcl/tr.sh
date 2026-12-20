J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr; Q=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/cpuq/tasks_gpu
ls -t $Q </dev/null | grep -i vi | head -5; f=$(ls -t $Q/*VI* </dev/null | head -1); echo "== $f"; cat $f </dev/null
echo ==; head -3 $J/order_extra </dev/null
