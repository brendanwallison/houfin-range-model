#!/bin/bash
# usage: intromix_run2.sh (adds IMX_OV / IMX_INIT overrides) TAG CORES THREADS [ENV=VAL ...]   (patch_intromix tree code_cand7jr5_flm, terms stage at the corrected optimum)
SP=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad; D=$SP/fixattr; O=/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR
TAG=$1; CO=$2; TH=$3; shift 3
. $SP/screen/armcfg.sh; armcfg KA_FP_F || exit 3
export HOUFIN_SETTLE_PERPIECE=1 HOUFIN_PATH_FINE=1 HOUFIN_OOR_HINGE=1 HOUFIN_BBL_SAFELOG=1 HOUFIN_BAND_SETTLE=1
export HOUFIN_FLOOR_N50=10 HOUFIN_JUV_WHOLE_RENORM=1 HOUFIN_DISEASE_COHERENT=1 HOUFIN_BBL_RESYEAR=1 HOUFIN_BBL_K0=1 HOUFIN_SPINUP_RES_CARRY=1
for kv in "$@"; do export "$kv"; done
K0=/mnt/e/Datasets/houfin/grid54/sandbox/RENORM_JUV/bbl_adult_marray_k0season.npz; PC=/mnt/e/Datasets/houfin/grid54/sandbox/SCREEN/fits/KAJR5_final/best_params.npz
[ -e $O/run_$TAG ] && mv $O/run_$TAG $O/run_${TAG}_old$(date +%s)
TAG=$TAG RF_CODE=$SP/${IMX_CODE:-code_cand7jr5_flm} RF_OV=$D/${IMX_OV:-OV_KA_mv_FP_newprior_local.json} RF_BBL=$K0 RF_INIT=${IMX_INIT:-$PC} RF_STAGES=${IMX_STAGES:-terms} RF_CORES=$CO RF_THREADS=$TH bash $D/${IMX_RUNNER:-runrf_jvp.sh} > $O/log_$TAG.txt 2>&1; echo "$TAG rc $?"
