SCR=/scratch/07980/bwa386/houfin_cpuq/SCR
python3 - <<'PY'
import json
j=json.load(open('/scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_HERRC270K02VS0H10_F_gpu/seg1/result.json'))
print({k:j.get(k) for k in ('objective','gradient_l2','gradient_max','iterations','message')}); print('prior',j.get('prior'),j.get('prior_total'))
PY
for t in HERRC270SPL0K02_F_gpu/seg4 HERRC270K02VS0K1_F_gpu/seg1 HERRC270K02VS0H10_F_gpu/seg1 HERRC270K02VS0H10_F_gpu/seg2; do echo "== $t"; grep -o '"iteration": [0-9]*, "objective": [0-9.]*' $SCR/04_SCR_KAJR_$t.log | awk 'NR%8==1' | tail -5; done
