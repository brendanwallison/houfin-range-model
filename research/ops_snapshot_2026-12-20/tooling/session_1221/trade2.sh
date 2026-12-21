#!/bin/bash
# trade-off refits, other axes: introduced adult leaving .33 (first solution) / .12; intercept of juvenile survival -/+0.4; from the third start's latest point
SP=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad; D=$SP/fixattr; X=/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR; R=/mnt/e/Datasets/houfin/grid54/sandbox/ROLL/fdpts; P=/home/breallis/houfin/venv/bin/python
scp -q -o BatchMode=yes -o ControlPath=~/.ssh/cm-tacc tacc:/scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_4FNC_F_gpu/seg2/best_params.npz $R/4FNC_s2i770.npz || exit 1
$P - <<PY
import numpy as np
C=dict(np.load('$R/4FNC_s2i770.npz')); print({k:float(C[k]) for k in ('else_leave_juv','else_leave_ad','alpha_j','alpha_a','alpha_f','alpha_k')})
def w(t,**kv):
  D=dict(C); D.update({k:np.full_like(C[k],v) for k,v in kv.items()}); np.savez('$R/4FN%s_start.npz'%t,**D)
w('A33',else_leave_ad=.33); w('A14',else_leave_ad=.14)
PY
export NREP=1
for pr in A33:8-11,13-19 A14:20-31; do a=${pr%%:*}; c=${pr#*:}; g=vs_4fn$a; rm -f $X/rf_$g.json
 bash $D/terms_one.sh 4FNC $R/4FN${a}_start.npz $g $c 11 > $X/log_wrap_$g.txt 2>&1 &
 ( for n in $(seq 180); do [ -s $X/rf_$g.json ] && grep -q '"T"' $X/rf_$g.json && break; sleep 3; done; sleep 2; pkill -f -- "run_$g( |$)" ) & done; wait
$P -c "
import json
for t in ('vs_4fnA33','vs_4fnA14'):
  try: T=json.load(open('$X/rf_%s.json'%t))['T']; print(t,{k:round(v,1) for k,v in T.items() if abs(v)>.05},'data',round(T['total']-T['prior'],1))
  except Exception as e: print(t,'MISSING',e)"
