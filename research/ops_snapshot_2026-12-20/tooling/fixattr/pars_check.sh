#!/bin/bash
# 12-16 parsimony arms: terms at the corrected MAP (KAJR5_final) under each overlay, + the unchanged overlay as identity
D=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad/fixattr
R="bash $D/intromix_run2.sh"; X="IMX_RUNNER=runrf_jvp_mt.sh RF_MT=0 IMX_STAGES=terms IMX_CODE=code_cand7jr5_fl"
$R pars_spl0 8-11,13-16 8 $X IMX_OV=OV_KA_mv_FP_newprior_local_spl0.json &
sleep 10; $R pars_amp5 17-24 8 $X IMX_OV=OV_KA_mv_FP_newprior_local_amp5.json &
sleep 10; $R pars_amp5c 25-31 7 $X IMX_OV=OV_KA_mv_FP_newprior_local_amp5c.json &
wait
