#!/bin/bash
SP=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad; D=$SP/fixattr; X=/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR
P=/mnt/e/Datasets/houfin/grid54/sandbox/ROLL/04_SCR_KAJR_FINDW05_F_gpu/seg1.npz
FINE="HOUFIN_NATK_SHAPE=1 HOUFIN_NATK_SHAPE_SD=0.1 HOUFIN_NO_DEPCAP=1 HOUFIN_NO_AGEPRIOR=1 HOUFIN_DROP_DEAD=1 HOUFIN_DIS_NATW=1"
export RF_SIGMA=0.5; C="IMX_RUNNER=runrf_jvp_mts.sh RF_MT=0 IMX_STAGES=terms $FINE"
bash $D/intromix_run2.sh t_NPDW_start 8-11 4 $C IMX_INIT=$X/init_npdw05.npz IMX_CODE=code_cand7jr5_finnp HOUFIN_NATIVE_PRIOR=1 IMX_OV=OV_KA_mv_FP_newprior_fin_local.json &
bash $D/intromix_run2.sh t_ON2DW_start 13-16 4 $C IMX_INIT=$P IMX_CODE=code_cand7jr5_fin IMX_OV=OV_KA_mv_FP_newprior_finon2_local.json &
bash $D/intromix_run2.sh t_CAPDW_start 17-20 4 $C IMX_INIT=$P IMX_CODE=code_cand7jr5_fin IMX_OV=OV_KA_mv_FP_newprior_fincap25_local.json &
bash $D/intromix_run2.sh t_FDEPDW_start 21-24 4 $C IMX_INIT=$X/init_fdepdw05.npz IMX_CODE=code_cand7jr5_finfd HOUFIN_DEP_FIT=1 IMX_OV=OV_KA_mv_FP_newprior_fdep_local.json &
for t in t_NPDW_start t_ON2DW_start t_CAPDW_start t_FDEPDW_start; do ( while [ ! -s $X/rf_$t.json ]; do sleep 30; done; sleep 5; pkill -f -- "run_$t( |$)"; echo "$t stopped" ) & done
wait
