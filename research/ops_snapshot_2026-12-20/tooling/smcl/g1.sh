SCR=/scratch/07980/bwa386/houfin_cpuq/SCR; d=$SCR/04_SCR_KAJR_HERRC270SPL0K02_F_gpu
tail -1 $d/seg2.log | tr ',' '\n' | grep -iE 'grad|stop|reason|message|converg' | head -20
grep -iE 'stop|reason|CONVERG|ABNORMAL|warnflag' $d/seg2.log | tail -5 | cut -c1-250
grep -oE '"gradient_l2": ?[0-9.]+' $d/seg2.log | awk -F: 'NR%50==1{print NR, $2}' | tail -15
python3 -c "import numpy as np; z=np.load('$d/final_best_params.npz'); print(list(z.keys())[:40])" 2>&1 | tail -2
