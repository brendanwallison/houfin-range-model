#!/bin/bash
SP=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad; D=$SP/fixattr; X=/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR
P=/mnt/e/Datasets/houfin/grid54/sandbox/ROLL/K02_hops/K02_hops_r3_seg2_215733_herrx2.npz
FINE="HOUFIN_NATK_SHAPE=1 HOUFIN_NATK_SHAPE_SD=0.1 HOUFIN_NO_DEPCAP=1 HOUFIN_NO_AGEPRIOR=1 HOUFIN_DROP_DEAD=1 HOUFIN_DIS_NATW=1 HOUFIN_HERR=1 HOUFIN_HERR_BASIS=$X/herr_basis_c270.npz"
export RF_SIGMA=0.5 NREP=1
run(){ t=$1; co=$2; th=$3; shift 3
  bash $D/intromix_run2.sh $t $co $th IMX_RUNNER=runrf_jvp_mts.sh RF_MT=0 IMX_STAGES=terms $FINE IMX_CODE=code_cand7jr5_finherr IMX_INIT=$P "$@" &
  ( while [ ! -s $X/rf_$t.json ]; do sleep 20; done; sleep 5; pkill -f -- "run_$t( |$)" ) & }
run vs_h25x2 8-11,13-20 11 HOUFIN_HERR_SCALE=0.25 IMX_OV=OV_KA_mv_FP_newprior_finspl0k02_local.json
run vs_allx2 21-31 11 HOUFIN_HERR_SCALE=0.25 HOUFIN_ALLEE_K_LEARN=1 IMX_OV=OV_KA_mv_FP_newprior_finp01_local.json
wait
/home/breallis/houfin/venv/bin/python - <<'PY'
import json
X='/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR/'
for t in ['vs_h25x2','vs_allx2']:
    try: T=json.load(open(X+f'rf_{t}.json'))['T']; print(t, {k: round(v,1) for k,v in T.items() if k in ('total','prior','bbs','cbc_early','specimens','bbl_marray','natal_juv','natal_adult','nestwatch')})
    except Exception as e: print(t,'MISSING',e)
PY
