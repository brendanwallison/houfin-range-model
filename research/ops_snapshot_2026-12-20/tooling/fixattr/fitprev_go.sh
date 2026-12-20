#!/bin/bash
# 12-15 local refit previews (L-BFGS, 200 iterations, 8 threads each, MT off; cores 8-11,13-31 only)
bash /mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad/fixattr/intromix_run2.sh fitprev_mix 8-11,13-16 8 IMX_RUNNER=runrf_jvp_mt.sh RF_MT=0 IMX_STAGES=fit RF_FIT_ITERS=200 RF_FIT_READ_EVERY=5 IMX_CODE=code_cand7jr5_flm4 HOUFIN_INTRO_MIX=1 HOUFIN_INTRO_MIX_END=1 &
sleep 20
bash /mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad/fixattr/intromix_run2.sh fitprev_nshape 17-24 8 IMX_RUNNER=runrf_jvp_mt.sh RF_MT=0 IMX_STAGES=fit RF_FIT_ITERS=200 RF_FIT_READ_EVERY=5 IMX_CODE=code_cand7jr5_fls HOUFIN_NATK_SHAPE=1 HOUFIN_NATK_SHAPE_SD=0.1 &
sleep 20
bash /mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad/fixattr/intromix_run2.sh fitprev_both 25-31 8 IMX_RUNNER=runrf_jvp_mt.sh RF_MT=0 IMX_STAGES=fit RF_FIT_ITERS=200 RF_FIT_READ_EVERY=5 IMX_CODE=code_cand7jr5_fl IMX_OV=OV_KA_mv_FP_newprior_both_local.json IMX_INIT=/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR/init_both_KAJR5F280.npz &
wait
