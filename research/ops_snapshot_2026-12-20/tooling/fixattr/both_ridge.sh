#!/bin/bash
SP=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad; D=$SP/fixattr; O=/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR
. $SP/screen/armcfg.sh; armcfg KA_FP_F || exit 3
export HOUFIN_SETTLE_PERPIECE=1 HOUFIN_PATH_FINE=1 HOUFIN_OOR_HINGE=1 HOUFIN_BBL_SAFELOG=1 HOUFIN_BAND_SETTLE=1
export HOUFIN_FLOOR_N50=10 HOUFIN_JUV_WHOLE_RENORM=1 HOUFIN_DISEASE_COHERENT=1 HOUFIN_BBL_RESYEAR=1 HOUFIN_BBL_K0=1 HOUFIN_SPINUP_RES_CARRY=1
K0=/mnt/e/Datasets/houfin/grid54/sandbox/RENORM_JUV/bbl_adult_marray_k0season.npz; PC=/mnt/e/Datasets/houfin/grid54/sandbox/SCREEN/fits/KAJR5_final/best_params.npz
TAG=both_ridge RF_CODE=$SP/code_cand7jr5_fl RF_OV=$D/OV_KA_mv_FP_newprior_both_local.json RF_BBL=$K0 RF_INIT=$O/init_both_KAJR5F280.npz RF_STAGES=ridge RF_RIDGE_DROP=cbc_counts[3],natal. RF_MASS=/mnt/e/Datasets/houfin/grid54/sandbox/VI_JR/JR_mass.npz RF_CORES=24-31 RF_THREADS=8 bash $D/runrf_ridge.sh > $O/log_both_ridge.txt 2>&1; echo "ridge rc $?"
