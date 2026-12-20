SC=/scratch/07980/bwa386/houfin_cpuq/SCR
for t in FINDW05 FINCAP05; do s=$(ls -d $SC/04_SCR_KAJR_${t}_F_gpu/seg*/ | sort -V | tail -1); echo "$t $(grep -h '"objective"' $s/result.json)"
python3 -c "
import numpy as np; d=np.load('$s/best_params.npz')
sp=lambda x: np.log1p(np.exp(x)); sg=lambda x: 1/(1+np.exp(-x))
ks=[k for k in d.files if k.startswith('disease_') and d[k].size==1]
print('  ', ' '.join(f'{k[8:]}={float(d[k]):.3f}' for k in ks))
"; done
