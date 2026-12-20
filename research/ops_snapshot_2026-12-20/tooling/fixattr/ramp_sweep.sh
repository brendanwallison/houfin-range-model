#!/bin/bash
SP=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad; D=$SP/fixattr; O=/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR
. $SP/screen/armcfg.sh; armcfg KA_FP_F || exit 3
export HOUFIN_SETTLE_PERPIECE=1 HOUFIN_PATH_FINE=1 HOUFIN_OOR_HINGE=1 HOUFIN_BBL_SAFELOG=1 HOUFIN_BAND_SETTLE=1
export HOUFIN_FLOOR_N50=10 HOUFIN_JUV_WHOLE_RENORM=1 HOUFIN_DISEASE_COHERENT=1 HOUFIN_BBL_RESYEAR=1 HOUFIN_BBL_K0=1 HOUFIN_SPINUP_RES_CARRY=1 HOUFIN_INTRO_RAMP=1 HOUFIN_INTRO_RAMP_SD=0.3 HOUFIN_INTRO_RAMP_MASK=/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR/intro_ramp_mask_east92.npz
K0=/mnt/e/Datasets/houfin/grid54/sandbox/RENORM_JUV/bbl_adult_marray_k0season.npz; PC=/mnt/e/Datasets/houfin/grid54/sandbox/SCREEN/fits/KAJR5_final/best_params.npz
TAG=ramp_sweep RF_CODE=$SP/code_cand7jr5_flr RF_OV=$D/OV_KA_mv_FP_newprior_local.json RF_BBL=$K0 RF_INIT=$PC RF_STAGES=interp RF_SWEEP=intro_ramp_logm0:0,-1.1889,-2.3105,-4.0132 RF_CORES=16-31 RF_THREADS=16 bash $D/runrf_ridge.sh > $O/log_ramp_sweep.txt 2>&1; echo "ramp rc $?"
