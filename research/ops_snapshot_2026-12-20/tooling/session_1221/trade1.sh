#!/bin/bash
# trade-off refits, high side: .45 with alpha_j +0.3 (first solution has +0.3), .37 alone
SP=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad; D=$SP/fixattr; X=/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR; R=/mnt/e/Datasets/houfin/grid54/sandbox/ROLL/fdpts; P=/home/breallis/houfin/venv/bin/python
$P - <<PY
import numpy as np
C=dict(np.load('$R/4FNC_i1110.npz')); print('base else_leave_juv',C['else_leave_juv'],'else_leave_ad',C['else_leave_ad'])
for t,v,s in (('45b',.45,.3),('37',.37,0.)):
  D=dict(C); D['alpha_j']=C['alpha_j']+s; D['else_leave_juv']=np.full_like(C['else_leave_juv'],v); np.savez('$R/4FNT%s_start.npz'%t,**D)
PY
export NREP=1
for pr in 45b:8-11,13-19 37:20-31; do a=${pr%%:*}; c=${pr#*:}; g=vs_4fnt$a; rm -f $X/rf_$g.json
 bash $D/terms_one.sh 4FNC $R/4FNT${a}_start.npz $g $c 11 > $X/log_wrap_$g.txt 2>&1 &
 ( for n in $(seq 180); do [ -s $X/rf_$g.json ] && grep -q '"T"' $X/rf_$g.json && break; sleep 3; done; sleep 2; pkill -f -- "run_$g( |$)" ) & done; wait
$P -c "
import json
for t in ('vs_4fnt45b','vs_4fnt37'):
  try: T=json.load(open('$X/rf_%s.json'%t))['T']; print(t,{k:round(v,1) for k,v in T.items() if abs(v)>.05},'data',round(T['total']-T['prior'],1))
  except Exception as e: print(t,'MISSING',e)"
