#!/bin/bash
S=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad; R=/mnt/e/Datasets/houfin/grid54/sandbox/ROLL
export FF_EXPORT="HOUFIN_FLOOR_N50=10 HOUFIN_NATK_SHAPE=1 HOUFIN_NATK_SHAPE_SD=0.1 HOUFIN_NO_DEPCAP=1 HOUFIN_NO_AGEPRIOR=1 HOUFIN_DROP_DEAD=1 HOUFIN_DIS_NATW=1 HOUFIN_NO_WSEV=1"
export FF_CODE=$S/code_cand7jr5_fin FF_OVERLAY=$S/fixattr/OV_KA_mv_FP_newprior_fin_local.json FF_MAP_PARAMS=$R/04_SCR_KAJR_FINDWNS05_F_gpu/seg1.npz FF_CORES=23-26 FF_THREADS=4
bash $S/finalfig_dwns/run_arm.sh $S/herr/mk_mean_init_dwns.py
