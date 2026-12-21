Q=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/cpuq/tasks_gpu; cd $Q
n=04_SCR_KAJR_HERRC270K02VZS5H10_F_gpu
sed 's/HERRC270K02VZS5H25/HERRC270K02VZS5H10/g; s/HOUFIN_HERR_SCALE=0.25/HOUFIN_HERR_SCALE=0.1/; s/_herrx2.npz/_herrx5.npz/' 04_SCR_KAJR_HERRC270K02VZS5H25_F_gpu.task > $n.task.stage
sed -i '1s/.*/# 12-21 variant VZS5H10 of the four-field sd-.2 model: 5-yr DESK smoothing + error-field scale .1 (raw x5 start = same correction; ledger 1183). Start = four-field restart-3 seg2 best (215,733.8)./' $n.task.stage
grep -oE "HOUFIN_ZSMOOTH=[0-9]+|HOUFIN_HERR_SCALE=[0-9.]+|INIT=\"[^\"]*\"|RUNDIR=\"[^\"]*\"" $n.task.stage | sort | uniq -c
