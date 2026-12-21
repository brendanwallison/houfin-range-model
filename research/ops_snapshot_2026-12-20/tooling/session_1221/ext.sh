B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; Q=$B/runs/cpuq/tasks_gpu; J=$B/runs/jr; n=04_SCR_KAJR_HERRC270K02VZS5_F_gpu
ls $B/runs/cpuq/done | grep ZS5
sed -i 's/^MAXIT="3000"/MAXIT="6000"/' $Q/$n.task; cp $Q/$n.task $J/staged/; grep -n MAXIT= $Q/$n.task
rm -f $B/runs/cpuq/done/$n
sed -n 1,30p $J/roll_node.sh | grep -n "lane\|sleep\|remaining\|done" | head -20
sleep 45; tail -3 $J/roll.log | cut -c1-180
