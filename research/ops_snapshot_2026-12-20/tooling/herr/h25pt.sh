#!/bin/bash
# start check: unsmoothed four-field at error scale .25 from the scale-.1 run's seg2 point (raw x0.4 = same correction); control = scale .1 at that point
SP=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad; D=$SP/fixattr; X=/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR; R=/mnt/e/Datasets/houfin/grid54/sandbox/ROLL/fdpts
for f in fd_one terms_one ro_one ho_auto2.sh.new; do bash -n $D/${f%.sh.new}$( [ $f = ho_auto2.sh.new ] && echo .sh.new || echo .sh) || exit 1; done
scp -q -o ControlPath=~/.ssh/cm-tacc tacc:/scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_HERRC270K02VS0H10_F_gpu/seg2/best_params.npz $R/VS0H10_seg2.npz || exit 1
/home/breallis/houfin/venv/bin/python -c "
import numpy as np; z=dict(np.load('$R/VS0H10_seg2.npz'))
for k in ('herr_a_raw','herr_g_raw'): z[k]=z[k]*0.4
np.savez('$R/VS0H10_seg2_x04.npz',**z)"
FINE="HOUFIN_NATK_SHAPE=1 HOUFIN_NATK_SHAPE_SD=0.1 HOUFIN_NO_DEPCAP=1 HOUFIN_NO_AGEPRIOR=1 HOUFIN_DROP_DEAD=1 HOUFIN_DIS_NATW=1 HOUFIN_HERR=1 HOUFIN_HERR_BASIS=$X/herr_basis_c270.npz"
export RF_SIGMA=0.5 NREP=1; rm -f $X/rf_vs_h10c.json $X/rf_vs_s0h25.json
run(){ t=$1; co=$2; th=$3; shift 3
 bash $D/intromix_run2.sh $t $co $th IMX_RUNNER=runrf_jvp_mts.sh RF_MT=0 IMX_STAGES=terms $FINE IMX_CODE=code_cand7jr5_finherr IMX_OV=OV_KA_mv_FP_newprior_finspl0k02_local.json "$@" > /dev/null 2>&1 &
 ( for n in $(seq 100); do [ -s $X/rf_$t.json ] && break; sleep 4; done; sleep 2; pkill -f -- "run_$t( |$)" ) & }
run vs_h10c 8-11,13-18 10 HOUFIN_HERR_SCALE=0.1 IMX_INIT=$R/VS0H10_seg2.npz
run vs_s0h25 19-31 13 HOUFIN_HERR_SCALE=0.25 IMX_INIT=$R/VS0H10_seg2_x04.npz
wait
scp -q -o ControlPath=~/.ssh/cm-tacc $R/VS0H10_seg2_x04.npz tacc:/scratch/07980/bwa386/houfin_cpuq/SCR/S0H10_seg2_216304_x04.npz
/home/breallis/houfin/venv/bin/python -c "
import json
for t in ('vs_h10c','vs_s0h25'):
  try: T=json.load(open('$X/rf_%s.json'%t))['T']; print(t,'total',round(T['total'],1),'prior',round(T['prior'],1),'data',round(T['total']-T['prior'],1))
  except Exception as e: print(t,'MISSING',e)"
