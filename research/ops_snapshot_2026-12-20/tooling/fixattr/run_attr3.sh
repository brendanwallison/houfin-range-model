#!/bin/bash
# Which data terms move the habitat-field amplitudes (w_scale_raw[0..3]) when each fix is switched on, at the KA_FP_F MAP
SP=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad; D=$SP/fixattr
O=/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR; . $SP/screen/armcfg.sh; armcfg KA_FP_F || exit 3
export HOUFIN_SETTLE_PERPIECE=1 HOUFIN_PATH_FINE=1 HOUFIN_OOR_HINGE=1 HOUFIN_BBL_SAFELOG=1 HOUFIN_BAND_SETTLE=1
export RF_JVP_NAMES='w_scale_raw[0],w_scale_raw[1],w_scale_raw[2],w_scale_raw[3]'
PC=/mnt/e/Datasets/houfin/grid54/sandbox/SCREEN/fits/KA_FP_F/best_params.npz; K0=/mnt/e/Datasets/houfin/grid54/sandbox/RENORM_JUV/bbl_adult_marray_k0season.npz
B0=/work/07980/bwa386/ls6/houfin/research/takeover_claude/inits/bbl_adult_marray.npz
arm() { local tag=$1 c=$2 th=$3 bbl=$4; shift 4
  ( unset HOUFIN_JUV_WHOLE_RENORM HOUFIN_DISEASE_COHERENT HOUFIN_BBL_RESYEAR HOUFIN_BBL_K0 HOUFIN_SPINUP_RES_CARRY; for s in "$@"; do export $s=1; done
    TAG=$tag RF_CODE=$SP/code_cand7jr5_test RF_OV=$OVL RF_BBL=$bbl RF_INIT=$PC RF_STAGES=jvp RF_CORES=$c RF_THREADS=$th bash $D/runrf_jvp.sh > $O/log_$tag.txt 2>&1; echo "$tag rc $?" >> $O/status3.txt ) ; }
arm ws_off 13-19 7 $B0 & arm ws_juv 20-25 6 $B0 HOUFIN_JUV_WHOLE_RENORM & arm ws_dis 26-31 6 $B0 HOUFIN_DISEASE_COHERENT & wait
arm ws_k0 13-19 7 $K0 HOUFIN_BBL_K0 & arm ws_all5 20-25 6 $K0 HOUFIN_JUV_WHOLE_RENORM HOUFIN_DISEASE_COHERENT HOUFIN_BBL_RESYEAR HOUFIN_BBL_K0 HOUFIN_SPINUP_RES_CARRY & wait
echo DONE3 >> $O/status3.txt
