d=/scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_HERRC270K02VP01_F_gpu
python3 -c "
import json; r=json.load(open('$d/seg1/result.json')); print(r['objective'], r['start_objective'], 'l2', r['gradient_l2'], r['iterations'], r['f_evals'], r['message'])"
grep -oE -- '--perturb [^ ]+ --seed [0-9]+' $d/seg2.log | head -1; head -c 600 $d/seg2.log | tr '\n' ' ' | cut -c1-300
