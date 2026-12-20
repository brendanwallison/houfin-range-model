#!/bin/bash
# Per-fix attribution at the current optimum (KA_FP_F): per-term d/d(alpha_a, alpha_j, alpha_f, alpha_k), one fix on at a time.
SP=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad; D=$SP/fixattr
O=/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR; mkdir -p $O
. $SP/screen/armcfg.sh; armcfg KA_FP_F || exit 3
export HOUFIN_SETTLE_PERPIECE=1 HOUFIN_PATH_FINE=1 HOUFIN_OOR_HINGE=1 HOUFIN_BBL_SAFELOG=1 HOUFIN_BAND_SETTLE=1
PC=/mnt/e/Datasets/houfin/grid54/sandbox/SCREEN/fits/KA_FP_F/best_params.npz; K0=/mnt/e/Datasets/houfin/grid54/sandbox/RENORM_JUV/bbl_adult_marray_k0season.npz
OVN=$D/OV_KA_mv_FP_newprior_local.json
arm() { # tag cores threads ov bbl switches...
  local tag=$1 c=$2 th=$3 ov=$4 bbl=$5; shift 5
  ( unset HOUFIN_JUV_WHOLE_RENORM HOUFIN_DISEASE_COHERENT HOUFIN_BBL_RESYEAR HOUFIN_BBL_K0 HOUFIN_SPINUP_RES_CARRY; for s in "$@"; do export $s=1; done
    TAG=$tag RF_CODE=$SP/code_cand7jr5_test RF_OV=$ov RF_BBL=$bbl RF_INIT=$PC RF_STAGES=jvp RF_CORES=$c RF_THREADS=$th bash $D/runrf_jvp.sh > $O/log_$tag.txt 2>&1; echo "$tag rc $?" >> $O/status.txt )
}
B0=/work/07980/bwa386/ls6/houfin/research/takeover_claude/inits/bbl_adult_marray.npz
L1="8-11,13-15"; L2=16-23; L3=24-31
( arm off $L1 7 $OVL $B0; arm resy $L1 7 $OVL $B0 HOUFIN_BBL_RESYEAR; arm all5 $L1 7 $OVL $K0 HOUFIN_JUV_WHOLE_RENORM HOUFIN_DISEASE_COHERENT HOUFIN_BBL_RESYEAR HOUFIN_BBL_K0 HOUFIN_SPINUP_RES_CARRY ) &
( arm juv $L2 8 $OVL $B0 HOUFIN_JUV_WHOLE_RENORM; arm k0 $L2 8 $OVL $K0 HOUFIN_BBL_K0; arm all5p $L2 8 $OVN $K0 HOUFIN_JUV_WHOLE_RENORM HOUFIN_DISEASE_COHERENT HOUFIN_BBL_RESYEAR HOUFIN_BBL_K0 HOUFIN_SPINUP_RES_CARRY ) &
( arm dis $L3 8 $OVL $B0 HOUFIN_DISEASE_COHERENT; arm carry $L3 8 $OVL $B0 HOUFIN_SPINUP_RES_CARRY; arm prior $L3 8 $OVN $B0 ) &
wait; echo FIXATTR_DONE >> $O/status.txt
