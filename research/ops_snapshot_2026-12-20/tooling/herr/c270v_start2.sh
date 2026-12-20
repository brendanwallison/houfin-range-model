#!/bin/bash
SP=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad; D=$SP/fixattr; X=/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR
P=/mnt/e/Datasets/houfin/grid54/sandbox/ROLL/interim/HERRC270_final.npz
P2=/mnt/e/Datasets/houfin/grid54/sandbox/ROLL/interim/HERRC270_final_x2.npz
FINE="HOUFIN_NATK_SHAPE=1 HOUFIN_NATK_SHAPE_SD=0.1 HOUFIN_NO_DEPCAP=1 HOUFIN_NO_AGEPRIOR=1 HOUFIN_DROP_DEAD=1 HOUFIN_DIS_NATW=1 HOUFIN_HERR=1 HOUFIN_HERR_BASIS=$X/herr_basis_c270.npz"
export RF_SIGMA=0.5; C="IMX_RUNNER=runrf_jvp_mts.sh RF_MT=0 IMX_STAGES=terms $FINE IMX_CODE=code_cand7jr5_finherr"
bash $D/intromix_run2.sh t_C270S25x2_start 8-11 4 $C IMX_INIT=$P2 HOUFIN_HERR_SCALE=0.25 IMX_OV=OV_KA_mv_FP_newprior_fin_local.json &
bash $D/intromix_run2.sh t_C270SPL0_start 13-17 5 $C IMX_INIT=$P HOUFIN_HERR_SCALE=0.5 IMX_OV=OV_KA_mv_FP_newprior_finspl0_local.json &
bash $D/intromix_run2.sh t_C270K02_start 18-22 5 $C IMX_INIT=$P HOUFIN_HERR_SCALE=0.5 IMX_OV=OV_KA_mv_FP_newprior_fink02_local.json &
for t in t_C270S25x2_start t_C270SPL0_start t_C270K02_start; do ( while [ ! -s $X/rf_$t.json ]; do sleep 30; done; sleep 5; pkill -f -- "run_$t( |$)"; echo "$t stopped" ) & done
wait
