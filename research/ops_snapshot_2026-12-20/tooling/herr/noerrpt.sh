#!/bin/bash
# start check: four-field sd-.2 model with NO error field; start = scale-.1 end point with the error coefficients dropped; control = scale .1 at that point
SP=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad; D=$SP/fixattr; X=/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR; R=/mnt/e/Datasets/houfin/grid54/sandbox/ROLL/fdpts; P=/home/breallis/houfin/venv/bin/python
pkill -f -- 'run_fd_K02VS0H25_seg1_[012]( |$)'; pkill -f '/fd_par\.sh'; sleep 1
$P - <<PY
import numpy as np
z=dict(np.load('$R/HERRC270K02VS0H10_seg3.npz')); print('dropped',[k for k in z if k.startswith('herr_')])
np.savez('$R/4f_noerr_start.npz',**{k:v for k,v in z.items() if not k.startswith('herr_')})
PY
FINE="HOUFIN_NATK_SHAPE=1 HOUFIN_NATK_SHAPE_SD=0.1 HOUFIN_NO_DEPCAP=1 HOUFIN_NO_AGEPRIOR=1 HOUFIN_DROP_DEAD=1 HOUFIN_DIS_NATW=1"
export RF_SIGMA=0.5 NREP=1; t=vs_s0h0; rm -f $X/rf_$t.json
bash $D/intromix_run2.sh $t 8-11,13-31 23 IMX_RUNNER=runrf_jvp_mts.sh RF_MT=0 IMX_STAGES=terms $FINE IMX_CODE=code_cand7jr5_finherr IMX_INIT=$R/4f_noerr_start.npz IMX_OV=OV_KA_mv_FP_newprior_finspl0k02_local.json > $X/log_wrap_$t.txt 2>&1 &
( for n in $(seq 300); do [ -s $X/rf_$t.json ] && break; sleep 3; done; sleep 2; pkill -f -- "run_$t( |$)" ) & wait
$P -c "
import json
for t in ('t_K02VS0H10_seg3','vs_s0h0'):
  T=json.load(open('$X/rf_%s.json'%t))['T']; print(t,'total',round(T['total'],1),'prior',round(T['prior'],1),'data',round(T['total']-T['prior'],1),'bbs',round(T['bbs'],1),'oor',round(T['oor'],2))"
scp -q -o ControlPath=~/.ssh/cm-tacc $R/4f_noerr_start.npz tacc:/scratch/07980/bwa386/houfin_cpuq/SCR/S0H0_start.npz
