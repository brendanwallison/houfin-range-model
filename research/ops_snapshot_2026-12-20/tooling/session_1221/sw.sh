B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; Q=$B/runs/cpuq/tasks_gpu; J=$B/runs/jr; SCR=/scratch/07980/bwa386/houfin_cpuq/SCR
cp $SCR/04_SCR_KAJR_HERRC270K02VZS5_F_gpu/seg2/best_params.npz $SCR/ZS5_seg2_215423.npz
python3 -c "
import numpy as np; z=dict(np.load('$SCR/ZS5_seg2_215423.npz'))
for k in ('herr_a_raw','herr_g_raw'): z[k]=z[k]*5.0
np.savez('$SCR/ZS5_seg2_215423_herrx5.npz',**z); print('ok x5')"
n=04_SCR_KAJR_HERRC270K02VZS5H10_F_gpu; ls $SCR/$n 2>/dev/null
sed -i "s|^INIT=.*|INIT=\"$SCR/ZS5_seg2_215423_herrx5.npz\"|; 1s|Start = .*|Start = 5-yr smoothing run at 3,000 it (215,423.1, smooth) with error raw x5 (same correction).|" $Q/$n.task; cp $Q/$n.task $J/staged/; head -1 $Q/$n.task | cut -c1-260; grep ^INIT= $Q/$n.task
