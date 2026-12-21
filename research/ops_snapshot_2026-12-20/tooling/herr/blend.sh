#!/bin/bash
SP=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad; D=$SP/fixattr; X=/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR; R=/mnt/e/Datasets/houfin/grid54/sandbox/ROLL/fdpts; P=/home/breallis/houfin/venv/bin/python
$P - <<PY
import numpy as np
A=np.load('$R/LDRSW_start.npz'); L=np.load('/mnt/e/Datasets/houfin/grid54/sandbox/ROLL/04_SCR_KAJR_FINDWNS05_F_gpu/seg1.npz')
for t in (40,60,80): np.savez('$R/LDRSW_b%d.npz'%t,**{k:(1-t/100)*L[k]+t/100*A[k] for k in L.files})
for k in ('alpha_a','alpha_j','alpha_f','alpha_k'): print(k,'leader',float(L[k]),'swap',float(A[k]))
print('w_scale_raw',L['w_scale_raw'].round(2),A['w_scale_raw'].round(2))
PY
export NREP=1
for pr in 40:8-11,13-15 60:16-23 80:24-31; do t=${pr%%:*}; c=${pr#*:}; g=vs_ldrb$t; rm -f $X/rf_$g.json
 bash $D/terms_one.sh FINDWNS05SW $R/LDRSW_b$t.npz $g $c 8 > $X/log_wrap_$g.txt 2>&1 &
 ( for n in $(seq 400); do [ -s $X/rf_$g.json ] && grep -q '"T"' $X/rf_$g.json && break; sleep 3; done; sleep 2; pkill -f -- "run_$g( |$)" ) & done; wait
$P -c "
import json
for t in (40,60,80):
  T=json.load(open('$X/rf_vs_ldrb%d.json'%t))['T']; print(t,'total',round(T['total']),'oor',round(T['oor'],1),'bbs',round(T['bbs']),'cbc',round(T['cbc_early']),'range_abs',round(T['range_absence'],1),'prior',round(T['prior']))"
