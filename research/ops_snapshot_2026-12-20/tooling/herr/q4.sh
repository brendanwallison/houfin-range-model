SC=/scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_HERRS50REL_F_gpu
ls $SC
for l in $SC/seg*.log; do echo "== $l"; grep '"iteration"' $l | tail -1 | python3 -c "import sys,json;d=json.loads(sys.stdin.read());print(d['iteration'],round(d['objective'],2),'gl2',round(d['grad_l2']),'gmax',round(d['grad_max']))"; grep -h '"message"' $l | python3 -c "import sys,json;[print(json.loads(x)['message']) for x in sys.stdin]"; done
python3 -c "
import numpy as np
p=np.load('$SC/final_best_params.npz')
print({k:round(float(p[k]),4) for k in p.files if 'leave' in k})"
