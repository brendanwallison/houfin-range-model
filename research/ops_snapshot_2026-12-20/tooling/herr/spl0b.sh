#!/bin/bash
SP=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad; D=$SP/fixattr; X=/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR; I=/mnt/e/Datasets/houfin/grid54/sandbox/ROLL/interim
FINE="HOUFIN_NATK_SHAPE=1 HOUFIN_NATK_SHAPE_SD=0.1 HOUFIN_NO_DEPCAP=1 HOUFIN_NO_AGEPRIOR=1 HOUFIN_DROP_DEAD=1 HOUFIN_DIS_NATW=1 HOUFIN_HERR=1 HOUFIN_HERR_BASIS=$X/herr_basis_c270.npz"
export RF_SIGMA=0.5; C="IMX_RUNNER=runrf_jvp_mts.sh RF_MT=0 IMX_STAGES=terms $FINE IMX_CODE=code_cand7jr5_finherr HOUFIN_HERR_SCALE=0.5 IMX_OV=OV_KA_mv_FP_newprior_finspl0_local.json"
bash $D/intromix_run2.sh t_C270SPL0g0_start 13-17 5 $C IMX_INIT=$I/HERRC270_final_g0.npz &
bash $D/intromix_run2.sh t_C270SPL0ag0_start 18-22 5 $C IMX_INIT=$I/HERRC270_final_ag0.npz &
for t in t_C270SPL0g0_start t_C270SPL0ag0_start; do ( for i in $(seq 120); do [ -s $X/rf_$t.json ] && break; sleep 30; done; sleep 5; pkill -f -- "run_$t( |$)"; echo "$t stopped" ) & done
wait
