#!/bin/bash
SP=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad; D=$SP/fixattr; X=/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR
P=/mnt/e/Datasets/houfin/grid54/sandbox/ROLL/04_SCR_KAJR_FINDW05_F_gpu/seg1.npz
export RF_SIGMA=0.5; C="IMX_RUNNER=runrf_jvp_mts.sh RF_MT=0 IMX_STAGES=terms HOUFIN_NATK_SHAPE=1 HOUFIN_NATK_SHAPE_SD=0.1 HOUFIN_NO_DEPCAP=1 HOUFIN_NO_AGEPRIOR=1 HOUFIN_DROP_DEAD=1 HOUFIN_DIS_NATW=1 IMX_CODE=code_cand7jr5_fin IMX_INIT=$P"
bash $D/intromix_run2.sh t_DW05_ref 13-17 5 $C IMX_OV=OV_KA_mv_FP_newprior_fin_local.json &
bash $D/intromix_run2.sh t_DW05SPL0 18-22 5 $C IMX_OV=OV_KA_mv_FP_newprior_finspl0_local.json &
for t in t_DW05_ref t_DW05SPL0; do ( for i in $(seq 120); do [ -s $X/rf_$t.json ] && break; sleep 30; done; sleep 5; pkill -f -- "run_$t( |$)"; echo "$t stopped" ) & done
wait
