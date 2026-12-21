B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; Q=$B/runs/cpuq/tasks_gpu; J=$B/runs/jr; cd $Q
n=04_SCR_KAJR_HERRC270K02VZS5KF1_F_gpu
sed 's/HERRC270K02VKF1/HERRC270K02VZS5KF1/g; s/^export /export HOUFIN_ZSMOOTH=5 /' 04_SCR_KAJR_HERRC270K02VKF1_F_gpu.task > $n.task
sed -i '1s/.*/# 12-20 variant VZS5KF1 of the four-field sd-.2 model: DESK smoothed in time (5-yr, HOUFIN_ZSMOOTH=5) + Allee aggregation k fixed 1 (ledger 1178). Start = four-field restart-3 seg2 best (215,733.8)./' $n.task
cp $n.task $J/staged/; grep -oE "HOUFIN_ZSMOOTH=[0-9]+|jr_fin[a-z0-9]+\.json|RUNDIR=[^ ]*" $n.task | sort | uniq -c
cp $J/order_extra $J/order_extra.bak_1220j
sed -i '1s/HERRC270K02VZS11_F HERRC270K02VKF1_F/HERRC270K02VZS11_F HERRC270K02VZS5KF1_F HERRC270K02VKF1_F/' $J/order_extra; head -1 $J/order_extra | cut -c1-200
