#!/bin/bash
D=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad/fixattr; O=/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR; V=$O/vital_in
R="bash $D/intromix_run2.sh"; X="IMX_RUNNER=runrf_jvp_mt.sh RF_MT=0 IMX_STAGES=vital"
$R vit_mixF 8-11,13-16 8 $X IMX_CODE=code_cand7jr5_flm4 HOUFIN_INTRO_MIX=1 HOUFIN_INTRO_MIX_END=1 IMX_INIT=$V/mix_final.npz &
sleep 10
$R vit_nshapeF 17-24 8 $X IMX_CODE=code_cand7jr5_fls HOUFIN_NATK_SHAPE=1 HOUFIN_NATK_SHAPE_SD=0.1 IMX_INIT=$V/nshape_final.npz &
sleep 10
$R vit_bothF 25-31 7 $X IMX_CODE=code_cand7jr5_fl IMX_OV=OV_KA_mv_FP_newprior_both_local.json IMX_INIT=$V/both_final.npz &
wait
