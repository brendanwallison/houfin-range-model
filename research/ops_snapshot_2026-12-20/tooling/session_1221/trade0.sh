#!/bin/bash
# trade-off refits, start check: third start (4FNC_F latest) with introduced juvenile leaving set to a grid value
SP=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad; D=$SP/fixattr; X=/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR; R=/mnt/e/Datasets/houfin/grid54/sandbox/ROLL/fdpts; P=/home/breallis/houfin/venv/bin/python
scp -q -o BatchMode=yes -o ControlPath=~/.ssh/cm-tacc tacc:/scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_4FNC_F_gpu/seg1/best_params.npz $R/4FNC_i1110.npz || exit 1
$P - <<PY
import numpy as np
C=dict(np.load('$R/4FNC_i1110.npz')); print('base else_leave_juv',C['else_leave_juv'],'else_leave_ad',C['else_leave_ad'])
for t,v in (('20',.20),('45',.45)):
  D=dict(C); D['else_leave_juv']=np.full_like(C['else_leave_juv'],v); np.savez('$R/4FNT%s_start.npz'%t,**D)
PY
export NREP=1
for pr in 20:8-11,13-19 45:20-31; do a=${pr%%:*}; c=${pr#*:}; g=vs_4fnt$a; rm -f $X/rf_$g.json
 bash $D/terms_one.sh 4FNC $R/4FNT${a}_start.npz $g $c 11 > $X/log_wrap_$g.txt 2>&1 &
 ( for n in $(seq 180); do [ -s $X/rf_$g.json ] && grep -q '"T"' $X/rf_$g.json && break; sleep 3; done; sleep 2; pkill -f -- "run_$g( |$)" ) & done; wait
$P -c "
import json
for t in ('vs_4fnt20','vs_4fnt45','t_4fnc790'):
  try: T=json.load(open('$X/rf_%s.json'%t))['T']; print(t,{k:round(v,1) for k,v in T.items() if abs(v)>.05},'data',round(T['total']-T['prior'],1))
  except Exception as e: print(t,'MISSING',e)"
