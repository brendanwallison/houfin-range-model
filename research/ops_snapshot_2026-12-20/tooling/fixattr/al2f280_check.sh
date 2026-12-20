#!/bin/bash
SP=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad; D=$SP/fixattr; O=/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR
. $SP/screen/armcfg.sh; armcfg KA_FP_F || exit 3
export HOUFIN_SETTLE_PERPIECE=1 HOUFIN_PATH_FINE=1 HOUFIN_OOR_HINGE=1 HOUFIN_BBL_SAFELOG=1 HOUFIN_BAND_SETTLE=1
export HOUFIN_JUV_WHOLE_RENORM=1 HOUFIN_DISEASE_COHERENT=1 HOUFIN_BBL_RESYEAR=1 HOUFIN_BBL_K0=1 HOUFIN_SPINUP_RES_CARRY=1
K0=/mnt/e/Datasets/houfin/grid54/sandbox/RENORM_JUV/bbl_adult_marray_k0season.npz; PC=/mnt/e/Datasets/houfin/grid54/sandbox/SCREEN/fits/KAJR5_final/best_params.npz
TAG=al2f280_check RF_CODE=$SP/code_cand7jr5_test RF_OV=$D/OV_KA_mv_FP_newprior_al2f280_local.json RF_BBL=$K0 RF_INIT=/mnt/e/Datasets/houfin/grid54/sandbox/SCREEN/fits/KAJR5_AL2/best_params.npz RF_STAGES=terms RF_CORES=13-28 RF_THREADS=16 bash $D/runrf_jvp.sh > $O/log_al2f280_check.txt 2>&1; echo "al2 rc $?"
