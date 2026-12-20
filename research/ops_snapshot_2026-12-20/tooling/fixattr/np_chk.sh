#!/bin/bash
# 12-18 patch_natprior: (A) switch off on code_cand7jr5_finnp at FINSD05 = FINSD05 exactly; (B) switch on at the matched start (mu_sev + b a)
SP=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad; D=$SP/fixattr; R=/mnt/e/Datasets/houfin/grid54/sandbox/ROLL
FINE="HOUFIN_NATK_SHAPE=1 HOUFIN_NATK_SHAPE_SD=0.1 HOUFIN_NO_DEPCAP=1 HOUFIN_NO_AGEPRIOR=1 HOUFIN_DROP_DEAD=1"
export RF_SIGMA=0.5
bash $D/intromix_run2.sh t_NP_identA 8-11 4 IMX_RUNNER=runrf_jvp_mts.sh RF_MT=0 IMX_STAGES=terms IMX_INIT=$R/04_SCR_KAJR_FINSD05_F_gpu/seg2.npz IMX_CODE=code_cand7jr5_finnp $FINE IMX_OV=OV_KA_mv_FP_newprior_fin_local.json &
bash $D/intromix_run2.sh t_NP05_start 17-20 4 IMX_RUNNER=runrf_jvp_mts.sh RF_MT=0 IMX_STAGES=terms IMX_INIT=/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR/init_np05.npz IMX_CODE=code_cand7jr5_finnp $FINE HOUFIN_NATIVE_PRIOR=1 IMX_OV=OV_KA_mv_FP_newprior_fin_local.json &
wait
