#!/bin/bash
# 12-18: start checks for the SD .5 disease-map arms at the FINSD05 optimum (terms at SD .5 via runrf_jvp_mts.sh)
D=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad/fixattr
I=/mnt/e/Datasets/houfin/grid54/sandbox/ROLL/04_SCR_KAJR_FINSD05_F_gpu/seg2.npz
B="IMX_RUNNER=runrf_jvp_mts.sh RF_MT=0 IMX_STAGES=terms IMX_INIT=$I IMX_CODE=code_cand7jr5_fin HOUFIN_NATK_SHAPE=1 HOUFIN_NATK_SHAPE_SD=0.1 HOUFIN_NO_DEPCAP=1 HOUFIN_NO_AGEPRIOR=1 HOUFIN_DROP_DEAD=1 HOUFIN_DIS_NATW=1"
export RF_SIGMA=0.5
( bash $D/intromix_run2.sh t_FINDW05_start 13-16 4 $B IMX_OV=OV_KA_mv_FP_newprior_fin_local.json ) &
( bash $D/intromix_run2.sh t_FINDWNS05_start 25-29 5 $B HOUFIN_NO_WSEV=1 IMX_OV=OV_KA_mv_FP_newprior_fin_local.json ) &
wait
bash $D/intromix_run2.sh t_FINDWSB05_start 13-16 4 $B IMX_OV=OV_KA_mv_FP_newprior_findwsb_local.json
