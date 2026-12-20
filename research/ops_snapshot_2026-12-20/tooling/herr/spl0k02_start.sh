#!/bin/bash
SP=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad; D=$SP/fixattr; X=/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR
P=/mnt/e/Datasets/houfin/grid54/sandbox/ROLL/04_SCR_KAJR_HERRC270SPL0_F_gpu/seg1.npz
FINE="HOUFIN_NATK_SHAPE=1 HOUFIN_NATK_SHAPE_SD=0.1 HOUFIN_NO_DEPCAP=1 HOUFIN_NO_AGEPRIOR=1 HOUFIN_DROP_DEAD=1 HOUFIN_DIS_NATW=1 HOUFIN_HERR=1 HOUFIN_HERR_BASIS=$X/herr_basis_c270.npz"
export RF_SIGMA=0.5; C="IMX_RUNNER=runrf_jvp_mts.sh RF_MT=0 IMX_STAGES=terms $FINE IMX_CODE=code_cand7jr5_finherr"
bash $D/intromix_run2.sh t_C270SPL0K02_start 13-20 8 $C IMX_INIT=$P HOUFIN_HERR_SCALE=0.5 IMX_OV=OV_KA_mv_FP_newprior_finspl0k02_local.json &
( while [ ! -s $X/rf_t_C270SPL0K02_start.json ]; do sleep 30; done; sleep 5; pkill -f -- "run_t_C270SPL0K02_start( |$)"; echo "stopped" ) &
wait
