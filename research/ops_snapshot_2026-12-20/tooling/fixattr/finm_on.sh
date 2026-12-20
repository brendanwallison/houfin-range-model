#!/bin/bash
D=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad/fixattr
/home/breallis/houfin/venv/bin/python $D/mk_finm_init.py || exit 1
export RF_SIGMA=0.1
bash $D/intromix_run2.sh t_FINMDW01_start 13-16 4 IMX_RUNNER=runrf_jvp_mts.sh RF_MT=0 IMX_STAGES=terms IMX_INIT=/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR/init_finmdw01.npz IMX_CODE=code_cand7jr5_finm HOUFIN_NATK_SHAPE=1 HOUFIN_NATK_SHAPE_SD=0.1 HOUFIN_NO_DEPCAP=1 HOUFIN_NO_AGEPRIOR=1 HOUFIN_DROP_DEAD=1 HOUFIN_DIS_NATW=1 HOUFIN_INTRO_MIX=1 HOUFIN_INTRO_MIX_END=1 IMX_OV=OV_KA_mv_FP_newprior_fin_local.json
