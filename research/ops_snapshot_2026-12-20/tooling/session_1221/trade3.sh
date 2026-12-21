#!/bin/bash
# trade-off refit, native juvenile leaving held at the previous leader's .349 (third solution .217); start = 4FNC final with that value
SP=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad; D=$SP/fixattr; X=/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR; R=/mnt/e/Datasets/houfin/grid54/sandbox/ROLL/fdpts; P=/home/breallis/houfin/venv/bin/python
$P - <<PY
import numpy as np
C=dict(np.load('$R/4FNC_final.npz')); print('native_leave_juv',float(C['native_leave_juv']))
D=dict(C); D['native_leave_juv']=np.full_like(C['native_leave_juv'],.349); np.savez('$R/4FNN35_start.npz',**D)
PY
g=vs_4fnn35; rm -f $X/rf_$g.json
bash $D/terms_one.sh 4FNC $R/4FNN35_start.npz $g 8-11,13-31 16 > $X/log_wrap_$g.txt 2>&1 &
( for n in $(seq 180); do [ -s $X/rf_$g.json ] && grep -q '"T"' $X/rf_$g.json && break; sleep 3; done; sleep 2; pkill -f -- "run_$g( |$)" ) & wait
$P -c "
import json; T=json.load(open('$X/rf_vs_4fnn35.json'))['T']; print({k:round(v,1) for k,v in T.items() if abs(v)>.05})"
