#!/bin/bash
SP=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad; D=$SP/fixattr; X=/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR
R=/mnt/e/Datasets/houfin/grid54/sandbox/ROLL/K02_hops
FINE="HOUFIN_NATK_SHAPE=1 HOUFIN_NATK_SHAPE_SD=0.1 HOUFIN_NO_DEPCAP=1 HOUFIN_NO_AGEPRIOR=1 HOUFIN_DROP_DEAD=1 HOUFIN_DIS_NATW=1 HOUFIN_HERR=1 HOUFIN_HERR_BASIS=$X/herr_basis_c270.npz"
export RF_SIGMA=0.5 NREP=1
t=vs_kf1
bash $D/intromix_run2.sh $t 17-31 15 IMX_RUNNER=runrf_jvp_mts.sh RF_MT=0 IMX_STAGES=terms $FINE IMX_CODE=code_cand7jr5_finherr HOUFIN_HERR_SCALE=0.5 IMX_INIT=$R/r3_seg2_215733.npz IMX_OV=OV_KA_mv_FP_newprior_finkf1_local.json &
( while [ ! -s $X/rf_$t.json ]; do sleep 20; done; sleep 5; pkill -f -- "run_$t( |$)" ) & wait
/home/breallis/houfin/venv/bin/python -c "
import json; T=json.load(open('$X/rf_$t.json'))['T']; print('$t', {k: round(v,1) for k,v in T.items() if k in ('total','prior','bbs','cbc_early','specimens','bbl_marray','natal_juv','natal_adult','oor','range_absence')}, 'data', round(T['total']-T['prior'],1))"
