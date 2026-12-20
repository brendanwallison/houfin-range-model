#!/bin/bash
# 12-18 patch_depfit identity checks at the FINSD05 optimum (route SD .5): (A) switch off = FINSD05 exactly; (B) fitlogis with FIN's density slopes as DD, fitness slope 0 => same data terms
SP=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad; D=$SP/fixattr; R=/mnt/e/Datasets/houfin/grid54/sandbox/ROLL
P=$R/04_SCR_KAJR_FINSD05_F_gpu/seg2.npz
FINE="HOUFIN_NATK_SHAPE=1 HOUFIN_NATK_SHAPE_SD=0.1 HOUFIN_NO_DEPCAP=1 HOUFIN_NO_AGEPRIOR=1 HOUFIN_DROP_DEAD=1"
export RF_SIGMA=0.5
bash $D/intromix_run2.sh t_FDEP_identA 13-16 4 IMX_RUNNER=runrf_jvp_mts.sh RF_MT=0 IMX_STAGES=terms IMX_INIT=$P IMX_CODE=code_cand7jr5_finfd $FINE IMX_OV=OV_KA_mv_FP_newprior_fin_local.json &
bash $D/intromix_run2.sh t_FDEP_identB 21-24 4 IMX_RUNNER=runrf_jvp_mts.sh RF_MT=0 IMX_STAGES=terms IMX_INIT=/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR/init_fdep_ident.npz IMX_CODE=code_cand7jr5_finfd $FINE HOUFIN_DEP_FIT=1 $(cat $D/fdep_dd.env) IMX_OV=OV_KA_mv_FP_newprior_fdep_local.json &
wait
