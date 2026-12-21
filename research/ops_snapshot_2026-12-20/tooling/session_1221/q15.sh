B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; J=$B/runs/jr
echo "stopped 12-21 01:30: 5-yr smoothing from a perturbed start re-parked by it 345 (ratio 15; ledger 1183): 5-yr smoothness is path luck; lane to VZS5H10" > $B/runs/cpuq/done/04_SCR_KAJR_HERRC270K02VZS5R_F_gpu
cp $J/order_extra $J/order_extra.bak_1221e; sed -i '1s/ HERRC270K02VZS5R_F / /' $J/order_extra; head -1 $J/order_extra | cut -c1-110
p=$(ssh -o StrictHostKeyChecking=no c301-001 "ps -eo pid,args | grep python | grep HERRC270K02VZS5R_F | grep -v grep | awk '{print \$1}'"); echo "pid $p"; [ -n "$p" ] && ssh c301-001 "kill $p"; sleep 20; tail -2 $J/roll.log | cut -c1-160; squeue -u bwa386 -h -o "%i %j %T %L" | grep claude
