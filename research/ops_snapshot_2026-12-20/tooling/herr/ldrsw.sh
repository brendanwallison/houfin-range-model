#!/bin/bash
# leader model started from the no-error-field four-field solution (high juvenile survival / low fecundity): second-solution test
SP=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad; D=$SP/fixattr; X=/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR; R=/mnt/e/Datasets/houfin/grid54/sandbox/ROLL/fdpts; P=/home/breallis/houfin/venv/bin/python
while pgrep -f '/fd_par\.sh' >/dev/null; do sleep 3; done
$P - <<PY
import numpy as np
z=dict(np.load('$R/HERRC270K02VS0H0_snap2.npz')); L=np.load('/mnt/e/Datasets/houfin/grid54/sandbox/ROLL/04_SCR_KAJR_FINDWNS05_F_gpu/seg1.npz')
z.pop('disease_w_sev',None); d=z['field_corr_deviation'].copy(); d[:,2]*=.2; z['field_corr_deviation']=d
assert set(z)==set(L.files), set(z)^set(L.files); np.savez('$R/LDRSW_start.npz',**z); print('start written')
PY
cd $D; for f in fd_one.sh terms_one.sh ro_one.sh; do grep -q 'FINDWNS05SW)' $f || { awk '{print} /^ *FINDWNS05\)/{l=$0; sub(/FINDWNS05\)/,"FINDWNS05SW)",l); print l}' $f > $f.new && bash -n $f.new && mv $f.new $f; }; grep -c 'FINDWNS05SW)' $f; done
t=vs_ldrsw; rm -f $X/rf_$t.json; export NREP=1
bash $D/terms_one.sh FINDWNS05SW $R/LDRSW_start.npz $t 8-11,13-24 16 > $X/log_wrap_$t.txt 2>&1 &
( for n in $(seq 300); do [ -s $X/rf_$t.json ] && grep -q '"T"' $X/rf_$t.json && break; sleep 3; done; sleep 2; pkill -f -- "run_$t( |$)" ) & wait
$P -c "
import json
T=json.load(open('$X/rf_$t.json'))['T']; print({k:round(v,1) for k,v in T.items()}); print('data',round(T['total']-T['prior'],1),'leader optimum total 211454.1 data 193579.2')"
scp -q -o ControlPath=~/.ssh/cm-tacc $R/LDRSW_start.npz tacc:/scratch/07980/bwa386/houfin_cpuq/SCR/LDRSW_start.npz && echo copied
