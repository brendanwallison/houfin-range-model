B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; Q=$B/runs/cpuq/tasks_gpu; SCR=/scratch/07980/bwa386/houfin_cpuq/SCR; OV=$B/refit1202/finch/scr/ov
python3 $B/inits/mk_p05.py $OV/OV_SCR_ddLw_c22_litad100_KA_mv_FP_jr_finspl0k02.json $OV/OV_SCR_ddLw_c22_litad100_KA_mv_FP_jr_finp05.json
python3 -c "
import numpy as np; s='$SCR/K02_hops_r3_seg2_215733.npz'; z=dict(np.load(s))
for k in ('herr_a_raw','herr_g_raw'): z[k]=z[k]*5.0
np.savez('$SCR/K02_hops_r3_seg2_215733_herrx5.npz', **z); print('ok x5')"
cd $Q
sed 's/HERRC270K02VP01/HERRC270K02VP05/g; s/jr_finp01.json/jr_finp05.json/; 1s/private sds .1/private sds .05/' 04_SCR_KAJR_HERRC270K02VP01_F_gpu.task > 04_SCR_KAJR_HERRC270K02VP05_F_gpu.task.stage
sed 's/HERRC270K02VK2/HERRC270K02VK15/g; s/HOUFIN_ALLEE_K_LOC=2.0/HOUFIN_ALLEE_K_LOC=1.5/' 04_SCR_KAJR_HERRC270K02VK2_F_gpu.task > 04_SCR_KAJR_HERRC270K02VK15_F_gpu.task.stage
sed 's/HERRC270K02VH25/HERRC270K02VH10/g; s/HOUFIN_HERR_SCALE=0.25/HOUFIN_HERR_SCALE=0.1/; s/_herrx2.npz/_herrx5.npz/' 04_SCR_KAJR_HERRC270K02VH25_F_gpu.task > 04_SCR_KAJR_HERRC270K02VH10_F_gpu.task.stage
for f in *VP05*.stage *VK15*.stage *VH10*.stage; do echo "== $f"; head -1 $f | cut -c1-200; grep -oE "HOUFIN_ALLEE_K_LOC=[0-9.]+|HOUFIN_HERR_SCALE=[0-9.]+|jr_fin[a-z0-9]+\.json|INIT=\"[^\"]*\"|HERRC270K02V[A-Z0-9]+" $f | sort | uniq -c; done
