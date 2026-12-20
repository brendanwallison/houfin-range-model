#!/bin/bash
# 12-15 vital-rate dumps (forward only), sequential, 4 threads on cores 28-31
D=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad/fixattr; O=/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR; V=$O/vital_in
R="bash $D/intromix_run2.sh"; C="28-31 4 IMX_RUNNER=runrf_jvp_mt.sh RF_MT=0 IMX_STAGES=vital"
$R vit_corr $C IMX_CODE=code_cand7jr5_fl
$R vit_mix $C IMX_CODE=code_cand7jr5_flm4 HOUFIN_INTRO_MIX=1 HOUFIN_INTRO_MIX_END=1 IMX_INIT=$V/mix.npz
$R vit_nshape $C IMX_CODE=code_cand7jr5_fls HOUFIN_NATK_SHAPE=1 HOUFIN_NATK_SHAPE_SD=0.1 IMX_INIT=$V/nshape.npz
$R vit_both0 $C IMX_CODE=code_cand7jr5_fl IMX_OV=OV_KA_mv_FP_newprior_both_local.json IMX_INIT=$O/init_both_KAJR5F280.npz
$R vit_both $C IMX_CODE=code_cand7jr5_fl IMX_OV=OV_KA_mv_FP_newprior_both_local.json IMX_INIT=$V/both.npz
