#!/bin/bash
# usage: run_4fn.sh SCRIPT.py [args]  (generic 4FN leader config runner)  (4FN config = fixattr/terms_one.sh 4FN line)
S=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad; R=/mnt/e/Datasets/houfin/grid54/sandbox/ROLL
export JAX_PLATFORMS=cpu
export FF_EXPORT="HOUFIN_FLOOR_N50=10 HOUFIN_NATK_SHAPE=1 HOUFIN_NATK_SHAPE_SD=0.1 HOUFIN_NO_DEPCAP=1 HOUFIN_NO_AGEPRIOR=1 HOUFIN_DROP_DEAD=1 HOUFIN_DIS_NATW=1 HOUFIN_NO_WSEV=1"
export FF_CODE=$S/code_cand7jr5_finherr FF_OVERLAY=$S/fixattr/OV_KA_mv_FP_newprior_finspl0k02_local.json FF_MAP_PARAMS=$R/fdpts/4FNC_final.npz FF_CORES=${FF_CORES:-23-26} FF_THREADS=4
bash $S/finalfig_dwns/run_arm.sh "$@"
