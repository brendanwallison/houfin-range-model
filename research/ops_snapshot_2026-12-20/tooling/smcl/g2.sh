SCR=/scratch/07980/bwa386/houfin_cpuq/SCR; d=$SCR/04_SCR_KAJR_HERRC270SPL0K02_F_gpu
ls $d/seg2 | head; f=$(ls $d/seg2/*.json 2>/dev/null | head -3); echo $f
for j in $d/seg2/*result*.json; do python3 -c "
import json,sys; r=json.load(open('$j')); print(list(r.keys()))
for k in r:
  if 'grad' in k.lower(): v=r[k]; print(k, v if not isinstance(v,dict) else sorted(v.items(), key=lambda kv:-abs(kv[1]) if isinstance(kv[1],(int,float)) else 0)[:12])
"; done
