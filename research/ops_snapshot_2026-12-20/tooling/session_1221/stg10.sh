B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; Q=$B/runs/cpuq/tasks_gpu; J=$B/runs/jr; SCR=/scratch/07980/bwa386/houfin_cpuq/SCR; cd $Q
n=04_SCR_KAJR_HERRC270K02VS0Z_F_gpu
sed "s/HERRC270K02VZS5_F/HERRC270K02VS0Z_F/g; s/HOUFIN_ZSMOOTH=5 //; s/^MAXIT=.*/MAXIT=\"3000\"/; s|^INIT=.*|INIT=\"$SCR/ZS5_seg2_215423.npz\"|" 04_SCR_KAJR_HERRC270K02VZS5_F_gpu.task > $n.task
sed -i '1s/.*/# 12-21 VS0Z = the unsmoothed four-field sd-.2 model (SPL0K02) started from the smooth 5-yr point (215,423.1): is smoothing needed only to reach the basin? (fd at this point smooth, ledger 1184)/' $n.task
grep -oE "HOUFIN_ZSMOOTH=[0-9]+|HOUFIN_HERR_SCALE=[0-9.]+|jr_fin[a-z0-9]+\.json|INIT=\"[^\"]*\"|RUNDIR=\"[^\"]*\"" $n.task | sort | uniq -c
cp $n.task $J/staged/; cp $J/order_extra $J/order_extra.bak_1221f
sed -i '1s/ HERRC270K02VZS5H10_F / HERRC270K02VZS5H10_F HERRC270K02VS0Z_F /' $J/order_extra; head -1 $J/order_extra | cut -c1-150
