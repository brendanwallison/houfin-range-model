#!/bin/bash
# four-field sd-.2 model, no error field, no regional severity: start checks from (A) its own solution, (B) the leader
SP=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad; D=$SP/fixattr; X=/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR; R=/mnt/e/Datasets/houfin/grid54/sandbox/ROLL/fdpts; P=/home/breallis/houfin/venv/bin/python
cd $D; for f in fd_one.sh terms_one.sh ro_one.sh; do cp $f $f.bak_1221q
 grep -q '4FNA)' $f || { awk '{print} /HERRC270K02VS0H0\)/{l=$0; sub(/HERRC270K02VS0H0\)/,"4FNA|4FNB)",l); sub(/HOUFIN_DIS_NATW=1/,"HOUFIN_DIS_NATW=1 HOUFIN_NO_WSEV=1",l); print l}' $f > $f.new && bash -n $f.new && mv $f.new $f; }; echo "$f $(grep -c '4FNA|4FNB)' $f) $(grep '4FNA' $f | grep -c NO_WSEV)"; done
$P - <<PY
import numpy as np
A=dict(np.load('$R/HERRC270K02VS0H0_final.npz')); A.pop('disease_w_sev'); np.savez('$R/4FNA_start.npz',**A)
B=dict(np.load('/mnt/e/Datasets/houfin/grid54/sandbox/ROLL/04_SCR_KAJR_FINDWNS05_F_gpu/seg1.npz')); d=B['field_corr_deviation'].copy(); d[:,2]*=5; B['field_corr_deviation']=d; assert set(A)==set(B); np.savez('$R/4FNB_start.npz',**B)
PY
export NREP=1
for pr in A:8-11,13-19 B:20-31; do a=${pr%%:*}; c=${pr#*:}; g=vs_4fn$a; rm -f $X/rf_$g.json
 bash $D/terms_one.sh 4FN$a $R/4FN${a}_start.npz $g $c 11 > $X/log_wrap_$g.txt 2>&1 &
 ( for n in $(seq 180); do [ -s $X/rf_$g.json ] && grep -q '"T"' $X/rf_$g.json && break; sleep 3; done; sleep 2; pkill -f -- "run_$g( |$)" ) & done; wait
$P -c "
import json
for t in 'AB':
  T=json.load(open('$X/rf_vs_4fn%s.json'%t))['T']; print(t,{k:round(v,1) for k,v in T.items() if abs(v)>.05},'data',round(T['total']-T['prior'],1))"
scp -q -o ControlPath=~/.ssh/cm-tacc $R/4FNA_start.npz $R/4FNB_start.npz tacc:/scratch/07980/bwa386/houfin_cpuq/SCR/ && echo copied
