#!/bin/bash
SP=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad; D=$SP/fixattr; X=/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR
R=/mnt/e/Datasets/houfin/grid54/sandbox/ROLL/K02VZS5
/home/breallis/houfin/venv/bin/python -c "
import numpy as np; z=dict(np.load('$R/seg2.npz'))
for k in ('herr_a_raw','herr_g_raw'): z[k]=z[k]*5.0
np.savez('$R/seg2_herrx5.npz', **z); print('ok x5')"
FDN="manifold_factor[2]" FDH="1e-5,1e-4" bash $D/fd_one.sh HERRC270SPL0K02 $R/seg2.npz fdZS0atZS5 8-11 4 &
FINE="HOUFIN_NATK_SHAPE=1 HOUFIN_NATK_SHAPE_SD=0.1 HOUFIN_NO_DEPCAP=1 HOUFIN_NO_AGEPRIOR=1 HOUFIN_DROP_DEAD=1 HOUFIN_DIS_NATW=1 HOUFIN_HERR=1 HOUFIN_HERR_BASIS=$X/herr_basis_c270.npz"
export RF_SIGMA=0.5 NREP=1; t=vs_zs5h10z
bash $D/intromix_run2.sh $t 13-16 4 IMX_RUNNER=runrf_jvp_mts.sh RF_MT=0 IMX_STAGES=terms $FINE IMX_CODE=code_cand7jr5_finherr HOUFIN_ZSMOOTH=5 HOUFIN_HERR_SCALE=0.1 IMX_INIT=$R/seg2_herrx5.npz IMX_OV=OV_KA_mv_FP_newprior_finspl0k02_local.json &
( while [ ! -s $X/rf_$t.json ]; do sleep 10; done; sleep 5; pkill -f -- "run_$t( |$)" ) &
wait
/home/breallis/houfin/venv/bin/python -c "
import json; X='$X/'
T=json.load(open(X+'rf_vs_zs5h10z.json'))['T']; print('zs5h10 from ZS5 point',round(T['total'],1),'prior',round(T['prior'],1),'data',round(T['total']-T['prior'],1),'oor',round(T['oor'],1))
print('unsmoothed at ZS5 point',{k:round(v['total']) for k,v in json.load(open(X+'rf_fdZS0atZS5.json')).get('fd',{}).items()})"
