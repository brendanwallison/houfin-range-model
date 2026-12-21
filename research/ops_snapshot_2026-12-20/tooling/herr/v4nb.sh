#!/bin/bash
SP=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad; D=$SP/fixattr; X=/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR; R=/mnt/e/Datasets/houfin/grid54/sandbox/ROLL/fdpts; P=/home/breallis/houfin/venv/bin/python
$P - <<PY
import numpy as np
B=dict(np.load('/mnt/e/Datasets/houfin/grid54/sandbox/ROLL/04_SCR_KAJR_FINDWNS05_F_gpu/seg1.npz')); d=B['field_corr_deviation'].copy()
np.savez('$R/4FNB_u.npz',**B); B['field_corr_deviation']=d*0; np.savez('$R/4FNB_z.npz',**B)
PY
export NREP=1
for pr in u:8-11,13-19 z:20-31; do a=${pr%%:*}; c=${pr#*:}; g=vs_4fnb$a; rm -f $X/rf_$g.json
 bash $D/terms_one.sh 4FNB $R/4FNB_$a.npz $g $c 11 > $X/log_wrap_$g.txt 2>&1 &
 ( for n in $(seq 180); do [ -s $X/rf_$g.json ] && grep -q '"T"' $X/rf_$g.json && break; sleep 3; done; sleep 2; pkill -f -- "run_$g( |$)" ) & done; wait
$P -c "
import json
for t in 'uz':
  T=json.load(open('$X/rf_vs_4fnb%s.json'%t))['T']; print(t,{k:round(v,1) for k,v in T.items() if abs(v)>.05},'data',round(T['total']-T['prior'],1))"
