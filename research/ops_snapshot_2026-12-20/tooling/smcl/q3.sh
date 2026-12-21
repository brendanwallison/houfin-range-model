J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr; Q=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/cpuq/tasks_gpu; SCR=/scratch/07980/bwa386/houfin_cpuq/SCR
python3 -c "
import numpy as np; s='$SCR/K02_hops_r3_seg2_215733.npz'; z=dict(np.load(s))
for k in ('herr_a_raw','herr_g_raw'): z[k]=z[k]*2.0
np.savez('$SCR/K02_hops_r3_seg2_215733_herrx2.npz', **z); print('ok')"
for v in H25 ALL; do n=04_SCR_KAJR_HERRC270K02V${v}_F_gpu; sed -i "s|^INIT=.*|INIT=\"$SCR/K02_hops_r3_seg2_215733_herrx2.npz\"|; 1s|Start = four-field restart-3 seg2 best (215,733.8)|Start = four-field restart-3 seg2 best (215,733.8) with error-field raw coefficients x2 (same correction at scale .25)|" $Q/$n.task; cp $Q/$n.task $J/staged/$n.task; grep '^INIT' $Q/$n.task; done
sed -i '1s/^HERRC270K02VP01_F HERRC270K02VK2_F HERRC270SPL0K02M1_F HERRC270SPL0K02M2_F /HERRC270K02VP01_F HERRC270K02VK2_F HERRC270SPL0K02_F HERRC270SPL0K02M1_F HERRC270SPL0K02M2_F /' $J/order_extra; head -1 $J/order_extra | cut -c1-120
