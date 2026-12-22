#!/bin/bash
# jsec.sh NAME T CORES (ledger 1278): secant start along the ridge 4FNJ27 final -> 4FNJ26F final, t steps beyond J26F; CPU start check
# fresh result tag per run (vs_<name>_sec), so no stale file can be read
SP=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad; D=$SP/fixattr; X=/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR; R=/mnt/e/Datasets/houfin/grid54/sandbox/ROLL/fdpts; P=/home/breallis/houfin/venv/bin/python
n=$1; t=$2; c=$3; l=$(echo $n | tr A-Z a-z); g=vs_4fn${l}_sec
[ -e $X/rf_$g.json ] && { echo "result $g exists already; pick a new name"; exit 1; }
$P - <<PY
import numpy as np
a=dict(np.load('$R/'+__import__('os').environ.get('SEC_A','4FNJ27_final.npz'))); b=dict(np.load('$R/'+__import__('os').environ.get('SEC_B','4FNJ26F_final.npz'))); D=dict(b)
for k in b:
    if b[k].dtype.kind=='f' and k in a and a[k].shape==b[k].shape: D[k]=b[k]+$t*(b[k]-a[k])
print('secant t=$t alpha_j',D['alpha_j'],'alpha_f',D['alpha_f'],'w_scale',D['w_scale_raw']); np.savez('$R/4FN${n}_start.npz',**D)
PY
export NREP=1
bash $D/terms_one.sh 4FNC $R/4FN${n}_start.npz $g $c 8 > $X/log_wrap_$g.txt 2>&1 &
( for i in $(seq 400); do [ -s $X/rf_$g.json ] && grep -q '"T"' $X/rf_$g.json && break; sleep 3; done; sleep 2; pkill -f -- "run_$g( |$)" ) & wait
$P -c "
import json
T=json.load(open('$X/rf_$g.json'))['T']; print('$n', {k:round(v,1) for k,v in T.items() if abs(v)>.05},'data',round(T['total']-T['prior'],1))"
