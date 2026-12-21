B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; Q=$B/runs/cpuq/tasks_gpu; SCR=/scratch/07980/bwa386/houfin_cpuq/SCR; cd $Q
n=04_SCR_KAJR_HERRC270K02VZS5K1S_F_gpu
sed "s/HERRC270K02VZS5KF1/HERRC270K02VZS5K1S/g; s|^INIT=.*|INIT=\"$SCR/ZS5_seg2_215423.npz\"|" 04_SCR_KAJR_HERRC270K02VZS5KF1_F_gpu.task > $n.task.stage
sed -i '1s/.*/# 12-21 variant VZS5K1S of the four-field sd-.2 model: 5-yr DESK smoothing + Allee aggregation k fixed 1, started from the smooth 5-yr point (215,423.1); first k = 1 attempt from the old start re-parked (1181). ledger 1184/' $n.task.stage
grep -oE "HOUFIN_ZSMOOTH=[0-9]+|jr_fin[a-z0-9]+\.json|INIT=\"[^\"]*\"|RUNDIR=\"[^\"]*\"|MAXIT=\"[0-9]+\"" $n.task.stage | sort | uniq -c
