#!/bin/bash
# start checks from the unsmoothed four-field run's own smooth end point (seg3, 215,431.3): control, k = 1, error scale .1 (raw x5)
SP=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad; D=$SP/fixattr; X=/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR
R=/mnt/e/Datasets/houfin/grid54/sandbox/ROLL/K02S0; mkdir -p $R
cp -u /mnt/e/Datasets/houfin/grid54/sandbox/ROLL/04_SCR_KAJR_HERRC270SPL0K02_F_gpu/seg3.npz $R/seg3.npz
/home/breallis/houfin/venv/bin/python -c "
import numpy as np; z=dict(np.load('$R/seg3.npz'))
for k in ('herr_a_raw','herr_g_raw'): z[k]=z[k]*5.0
np.savez('$R/seg3_herrx5.npz', **z); print('x5 written')"
FINE="HOUFIN_NATK_SHAPE=1 HOUFIN_NATK_SHAPE_SD=0.1 HOUFIN_NO_DEPCAP=1 HOUFIN_NO_AGEPRIOR=1 HOUFIN_DROP_DEAD=1 HOUFIN_DIS_NATW=1 HOUFIN_HERR=1 HOUFIN_HERR_BASIS=$X/herr_basis_c270.npz"
export RF_SIGMA=0.5 NREP=1
run(){ t=$1; co=$2; th=$3; shift 3
 bash $D/intromix_run2.sh $t $co $th IMX_RUNNER=runrf_jvp_mts.sh RF_MT=0 IMX_STAGES=terms $FINE IMX_CODE=code_cand7jr5_finherr "$@" > /dev/null 2>&1 &
 ( for n in $(seq 100); do [ -s $X/rf_$t.json ] && break; sleep 5; done; sleep 3; pkill -f -- "run_$t( |$)" ) & }
rm -f $X/rf_vs_s0base.json $X/rf_vs_s0k1.json $X/rf_vs_s0h10.json
run vs_s0base 8-11,13-15 7 HOUFIN_HERR_SCALE=0.5 IMX_INIT=$R/seg3.npz IMX_OV=OV_KA_mv_FP_newprior_finspl0k02_local.json
run vs_s0k1 16-23 8 HOUFIN_HERR_SCALE=0.5 IMX_INIT=$R/seg3.npz IMX_OV=OV_KA_mv_FP_newprior_finkf1_local.json
run vs_s0h10 24-31 8 HOUFIN_HERR_SCALE=0.1 IMX_INIT=$R/seg3_herrx5.npz IMX_OV=OV_KA_mv_FP_newprior_finspl0k02_local.json
wait
/home/breallis/houfin/venv/bin/python -c "
import json
for t in ('vs_s0base','vs_s0k1','vs_s0h10'):
  try: T=json.load(open('$X/rf_%s.json'%t))['T']; print(t,'total',round(T['total'],1),'prior',round(T['prior'],1),'data',round(T['total']-T['prior'],1),'bbs',round(T['bbs'],1))
  except Exception as e: print(t,'MISSING',e)"
