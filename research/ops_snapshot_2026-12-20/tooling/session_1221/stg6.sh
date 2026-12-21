Q=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/cpuq/tasks_gpu; cd $Q
sed 's/VZS5_/VZS3_/g; s/VZS5\b/VZS3/g; s/HOUFIN_ZSMOOTH=5/HOUFIN_ZSMOOTH=3/g' 04_SCR_KAJR_HERRC270K02VZS5_F_gpu.task > 04_SCR_KAJR_HERRC270K02VZS3_F_gpu.task.stage
sed -i '1s/.*/# 12-20 variant VZS3 of the four-field sd-.2 model: DESK smoothed in time, 3-yr window (HOUFIN_ZSMOOTH=3; window test after 11-yr re-parked, ledger 1179\/1180). Start = four-field restart-3 seg2 best (215,733.8)./' 04_SCR_KAJR_HERRC270K02VZS3_F_gpu.task.stage
sed 's/HERRC270K02VH25/HERRC270K02VZS5H25/g; s/^export /export HOUFIN_ZSMOOTH=5 /' 04_SCR_KAJR_HERRC270K02VH25_F_gpu.task > 04_SCR_KAJR_HERRC270K02VZS5H25_F_gpu.task.stage
sed -i '1s/.*/# 12-20 variant VZS5H25 of the four-field sd-.2 model: 5-yr DESK smoothing + error-field scale .25 (raw x2 start = same correction; ledger 1180). Start = four-field restart-3 seg2 best (215,733.8)./' 04_SCR_KAJR_HERRC270K02VZS5H25_F_gpu.task.stage
for f in *VZS3_F_gpu.task.stage *VZS5H25_F_gpu.task.stage; do echo "== $f"; grep -oE "HOUFIN_ZSMOOTH=[0-9]+|HOUFIN_HERR_SCALE=[0-9.]+|jr_fin[a-z0-9]+\.json|INIT=\"[^\"]*\"|RUNDIR=\"[^\"]*\"" $f | sort | uniq -c; done
