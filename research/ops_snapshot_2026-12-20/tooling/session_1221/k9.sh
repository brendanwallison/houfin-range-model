B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; ls -t $B/runs/cpuq/done | head -5
grep -n "done" $B/runs/jr/roll_node.sh | head -12
ssh -o StrictHostKeyChecking=no c301-004 "ps -eo pid,args | grep HERRC270K02VK2 | grep -v grep | cut -c1-200"
