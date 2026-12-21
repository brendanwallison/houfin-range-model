B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; J=$B/runs/jr
echo "stopped 12-21 00:50: 5-yr smoothing + k=1 re-parked by it 1000 (ratio ~11; ledger 1181); lane to VZS5H25" > $B/runs/cpuq/done/04_SCR_KAJR_HERRC270K02VZS5KF1_F_gpu
cp $J/order_extra $J/order_extra.bak_1221b; sed -i '1s/ HERRC270K02VZS5KF1_F / /' $J/order_extra; head -1 $J/order_extra | cut -c1-120
p=$(ssh -o StrictHostKeyChecking=no c301-001 "ps -eo pid,args | grep python | grep HERRC270K02VZS5KF1_F | grep -v grep | awk '{print \$1}'"); echo "pid $p"; [ -n "$p" ] && ssh c301-001 "kill $p"; sleep 60; tail -2 $J/roll.log | cut -c1-180
