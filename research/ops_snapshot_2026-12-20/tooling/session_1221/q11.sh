B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; Q=$B/runs/cpuq/tasks_gpu; J=$B/runs/jr; cd $Q
for v in ZS3 ZS5H25; do n=04_SCR_KAJR_HERRC270K02V${v}_F_gpu; mv $n.task.stage $n.task; cp $n.task $J/staged/; done
cp $J/order_extra $J/order_extra.bak_1221a
sed -i '1s/ HERRC270K02VP01_F / /; 1s/^HERRC270K02VP01_F //; 1s/ HERRC270K02VKF1_F HERRC270K02VH25_F HERRC270K02VALL_F HERRC270K02VP05_F HERRC270K02VH10_F HERRC270K02VK15_F/ HERRC270K02VZS3_F HERRC270K02VZS5H25_F/' $J/order_extra
head -1 $J/order_extra | cut -c1-200
echo "stopped 12-21 00:10: private sds .1 (unsmoothed) knife-edged at seg3 best (ratio 12; ledger 1180); lane to VZS3" > $B/runs/cpuq/done/04_SCR_KAJR_HERRC270K02VP01_F_gpu
p=$(ssh -o StrictHostKeyChecking=no c301-001 "ps -eo pid,args | grep python | grep HERRC270K02VP01_F | grep -v grep | awk '{print \$1}'"); echo "pid $p"; [ -n "$p" ] && ssh c301-001 "kill $p"; sleep 60; tail -3 $J/roll.log | cut -c1-180
