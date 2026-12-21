B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; Q=$B/runs/cpuq/tasks_gpu; J=$B/runs/jr; SCR=/scratch/07980/bwa386/houfin_cpuq/SCR; cd $Q
n=04_SCR_KAJR_HERRC270K02VZS5R_F_gpu
sed 's/HERRC270K02VZS5_F/HERRC270K02VZS5R_F/g' 04_SCR_KAJR_HERRC270K02VZS5_F_gpu.task > $n.task
sed -i '1s/.*/# 12-21 VZS5R = VZS5 (5-yr DESK smoothing) from a perturbed start (perturb .02, seed 13): is ZS5 smooth by structure or by its fitting path? (ledger 1181). Start = four-field restart-3 seg2 best (215,733.8) + jitter./' $n.task
grep -q 'perturb_next' $n.task && echo "perturb hook present"; grep -oE "RUNDIR=\"[^\"]*\"|HOUFIN_ZSMOOTH=[0-9]+" $n.task | sort | uniq -c
mkdir -p $SCR/$n; echo 13 > $SCR/$n/perturb_next
cp $n.task $J/staged/
cp $J/order_extra $J/order_extra.bak_1221c; sed -i '1s/ HERRC270K02VZS3_F HERRC270K02VZS5H25_F / HERRC270K02VZS5H25_F HERRC270K02VZS5R_F /' $J/order_extra; head -1 $J/order_extra | cut -c1-120
echo "stopped 12-21 00:55: 3-yr smoothing re-parked by it 62 (ratio 14-23; ledger 1181); lane to VZS5R" > $B/runs/cpuq/done/04_SCR_KAJR_HERRC270K02VZS3_F_gpu
p=$(ssh -o StrictHostKeyChecking=no c301-001 "ps -eo pid,args | grep python | grep HERRC270K02VZS3_F | grep -v grep | awk '{print \$1}'"); echo "pid $p"; [ -n "$p" ] && ssh c301-001 "kill $p"; sleep 60; tail -2 $J/roll.log | cut -c1-200
