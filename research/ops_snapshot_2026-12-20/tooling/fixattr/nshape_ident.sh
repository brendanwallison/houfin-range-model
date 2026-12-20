#!/bin/bash
SP=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad; D=$SP/fixattr; O=/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR
. $SP/screen/armcfg.sh; armcfg KA_FP_F || exit 3
export HOUFIN_SETTLE_PERPIECE=1 HOUFIN_PATH_FINE=1 HOUFIN_OOR_HINGE=1 HOUFIN_BBL_SAFELOG=1 HOUFIN_BAND_SETTLE=1
export HOUFIN_FLOOR_N50=10 HOUFIN_JUV_WHOLE_RENORM=1 HOUFIN_DISEASE_COHERENT=1 HOUFIN_BBL_RESYEAR=1 HOUFIN_BBL_K0=1 HOUFIN_SPINUP_RES_CARRY=1 HOUFIN_NATK_SHAPE=1 HOUFIN_NATK_SHAPE_SD=0.1
K0=/mnt/e/Datasets/houfin/grid54/sandbox/RENORM_JUV/bbl_adult_marray_k0season.npz; PC=/mnt/e/Datasets/houfin/grid54/sandbox/SCREEN/fits/KAJR5_final/best_params.npz
TAG=nshape_ident RF_CODE=$SP/code_cand7jr5_fls RF_OV=$D/OV_KA_mv_FP_newprior_local.json RF_BBL=$K0 RF_INIT=$PC RF_STAGES=terms RF_CORES=16-31 RF_THREADS=16 bash $D/runrf_jvp.sh > $O/log_nshape_ident.txt 2>&1; echo "nshape rc $?"
