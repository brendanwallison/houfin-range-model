#!/bin/bash
SP=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad; D=$SP/fixattr; X=/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR
P=/mnt/e/Datasets/houfin/grid54/sandbox/ROLL/04_SCR_KAJR_FINSD05_F_gpu/seg2.npz
FINE="HOUFIN_NATK_SHAPE=1 HOUFIN_NATK_SHAPE_SD=0.1 HOUFIN_NO_DEPCAP=1 HOUFIN_NO_AGEPRIOR=1 HOUFIN_DROP_DEAD=1"
export RF_SIGMA=0.5; C="IMX_RUNNER=runrf_jvp_mts.sh RF_MT=0 IMX_STAGES=terms IMX_INIT=$P IMX_CODE=code_cand7jr5_fin $FINE"
bash $D/intromix_run2.sh t_FINON205_start 13-16 4 $C IMX_OV=OV_KA_mv_FP_newprior_finon2_local.json &
bash $D/intromix_run2.sh t_FINCAP05_start 17-20 4 $C IMX_OV=OV_KA_mv_FP_newprior_fincap25_local.json &
for t in t_FINON205_start t_FINCAP05_start; do ( while [ ! -s $X/rf_$t.json ]; do sleep 30; done; sleep 5; pkill -f -- "run_$t( |$)"; echo "$t stopped" ) & done
wait
