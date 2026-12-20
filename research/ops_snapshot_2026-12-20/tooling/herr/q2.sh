SC=/scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_HERRS50REL_F_gpu
ls -la --time-style=+%H:%M $SC/seg1/ | head
python3 -c "
import numpy as np
p=np.load('$SC/seg1/best_params.npz')
print({k:round(float(p[k]),4) for k in p.files if 'leave' in k})"
grep '"iteration"' $SC/seg1.log | awk 'NR%40==0' | python3 -c "import sys,json;[print(d['iteration'],round(d['objective'],1),round(d['grad_l2'])) for d in map(json.loads,sys.stdin)]"
