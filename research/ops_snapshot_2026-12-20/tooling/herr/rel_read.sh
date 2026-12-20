SC=/scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_HERRREL05_F_gpu
ls $SC; ls $SC/seg4 | head -30
tail -25 $SC/seg4/*.log 2>/dev/null | tail -25
python3 - <<'PY'
import numpy as np,glob
p=np.load('/scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_HERRREL05_F_gpu/final_best_params.npz')
for k in p.files:
    if 'leave' in k: print(k, p[k])
PY
