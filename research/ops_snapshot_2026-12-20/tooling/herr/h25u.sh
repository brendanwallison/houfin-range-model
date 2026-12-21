#!/bin/bash
# start check: scale .25 four-field model started from the scale-.5 end point (error raws x2 = same correction)
SP=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad; D=$SP/fixattr; X=/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR; R=/mnt/e/Datasets/houfin/grid54/sandbox/ROLL/fdpts; P=/home/breallis/houfin/venv/bin/python
cd $D; for f in fd_one.sh terms_one.sh ro_one.sh; do grep -q 'VS0H25U)' $f || { awk '{print} /HERRC270K02VS0H25\)/{l=$0; sub(/VS0H25\)/,"VS0H25U)",l); print l}' $f > $f.new && bash -n $f.new && mv $f.new $f; }; grep -c 'VS0H25U)' $f; done
$P - <<PY
import numpy as np
z=dict(np.load('$R/HERRC270SPL0K02_seg4.npz'))
for k in ('herr_a_raw','herr_g_raw'): print(k,z[k].shape); z[k]=z[k]*2
np.savez('$R/S0H25U_start.npz',**z)
PY
export NREP=1
for pr in "SPL0K02:HERRC270SPL0K02_seg4:vs_u50:8-11,13-16" "K02VS0H25U:S0H25U_start:vs_u25:17-23,31"; do IFS=: read a f t c <<< "$pr"; rm -f $X/rf_$t.json
 bash $D/terms_one.sh HERRC270$a $R/$f.npz $t $c 8 > $X/log_wrap_$t.txt 2>&1 &
 ( for n in $(seq 300); do [ -s $X/rf_$t.json ] && grep -q '"T"' $X/rf_$t.json && break; sleep 3; done; sleep 2; pkill -f -- "run_$t( |$)" ) & done; wait
$P -c "
import json
for t in ('vs_u50','vs_u25'):
  T=json.load(open('$X/rf_%s.json'%t))['T']; print(t,'total',round(T['total'],1),'prior',round(T['prior'],1),'data',round(T['total']-T['prior'],2),'bbs',round(T['bbs'],2))"
scp -q -o ControlPath=~/.ssh/cm-tacc $R/S0H25U_start.npz tacc:/scratch/07980/bwa386/houfin_cpuq/SCR/S0H25U_start.npz && echo copied
