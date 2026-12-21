#!/bin/bash
# start check, simplified model from the leader's high-juvenile-survival solution: x = capacity deviations x5, u = unscaled
SP=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad; D=$SP/fixattr; X=/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR; R=/mnt/e/Datasets/houfin/grid54/sandbox/ROLL/fdpts; P=/home/breallis/houfin/venv/bin/python
$P - <<PY
import numpy as np
A=np.load('$R/4FNA_final.npz'); B=dict(np.load('/mnt/e/Datasets/houfin/grid54/sandbox/ROLL/04_SCR_KAJR_FINDWNS05SW_F_gpu/seg1.npz')); assert set(A.files)==set(B),set(A.files)^set(B)
d=B['field_corr_deviation'].copy(); np.savez('$R/4FNC_u.npz',**B); d[:,2]*=5; B['field_corr_deviation']=d; np.savez('$R/4FNC_x.npz',**B)
PY
export NREP=1
for pr in x:8-11,13-19 u:20-31; do a=${pr%%:*}; c=${pr#*:}; g=vs_4fnc$a; rm -f $X/rf_$g.json
 bash $D/terms_one.sh 4FNC $R/4FNC_$a.npz $g $c 11 > $X/log_wrap_$g.txt 2>&1 &
 ( for n in $(seq 200); do [ -s $X/rf_$g.json ] && grep -q '"T"' $X/rf_$g.json && break; sleep 3; done; sleep 2; pkill -f -- "run_$g( |$)" ) & done; wait
$P -c "
import json
for t in 'xu':
  T=json.load(open('$X/rf_vs_4fnc%s.json'%t))['T']; print(t,{k:round(v,1) for k,v in T.items() if abs(v)>.05},'data',round(T['total']-T['prior'],1))"
