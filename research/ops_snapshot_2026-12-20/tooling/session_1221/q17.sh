B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; Q=$B/runs/cpuq/tasks_gpu; J=$B/runs/jr; SCR=/scratch/07980/bwa386/houfin_cpuq/SCR
echo "stopped 12-21 02:10: 5-yr + error scale .25 from the old r3 start is knife-edged at it 1010 (ratios 116, 16; ledger 1184); rebuilt from the smooth ZS5 point as VZS5H25S" > $B/runs/cpuq/done/04_SCR_KAJR_HERRC270K02VZS5H25_F_gpu
python3 -c "
import numpy as np; z=dict(np.load('$SCR/ZS5_seg2_215423.npz'))
for k in ('herr_a_raw','herr_g_raw'): z[k]=z[k]*2.0
np.savez('$SCR/ZS5_seg2_215423_herrx2.npz',**z); print('ok x2')"
n=04_SCR_KAJR_HERRC270K02VZS5H25S_F_gpu
sed "s/HERRC270K02VZS5H25/HERRC270K02VZS5H25S/g; s|^INIT=.*|INIT=\"$SCR/ZS5_seg2_215423_herrx2.npz\"|" $Q/04_SCR_KAJR_HERRC270K02VZS5H25_F_gpu.task > $Q/$n.task.stage
sed -i '1s/.*/# 12-21 VZS5H25S = 5-yr DESK smoothing + error scale .25 started from the smooth 5-yr point (raw x2, same correction; ledger 1184)/' $Q/$n.task.stage
grep -oE "HOUFIN_ZSMOOTH=[0-9]+|HOUFIN_HERR_SCALE=[0-9.]+|INIT=\"[^\"]*\"|RUNDIR=\"[^\"]*\"" $Q/$n.task.stage | sort | uniq -c
cp $J/order_extra $J/order_extra.bak_1221g; sed -i '1s/ HERRC270K02VZS5H25_F / /' $J/order_extra; head -1 $J/order_extra | cut -c1-130
