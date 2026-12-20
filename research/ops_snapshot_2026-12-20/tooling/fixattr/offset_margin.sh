#!/bin/bash
SP=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad
. $SP/screen/armcfg.sh; armcfg KA_FP_F
export HOUFIN_JUV_WHOLE_RENORM=1 HOUFIN_DISEASE_COHERENT=1 HOUFIN_BBL_RESYEAR=1 HOUFIN_BBL_K0=1 HOUFIN_SPINUP_RES_CARRY=1 HOUFIN_FLOOR_N50=10
cd /tmp; env TAKEOVER_CODE_ROOT=$SP/code_cand7jr5_fl AGE_MODEL_CONFIG=$SP/fixattr/OV_KA_mv_FP_newprior_local.json HOUFIN_AJ_MEMB_SAFE=1 HOUFIN_SMOOTH_KINKS=1 HOUFIN_CONC_AT_MU0= \
  HOUFIN_SETTLE_PERPIECE=1 HOUFIN_PATH_FINE=1 HOUFIN_OOR_HINGE=1 HOUFIN_BBL_SAFELOG=1 HOUFIN_BAND_SETTLE=1 SBX_DEVICE=cpu SBX_THREADS=8 SBX_CORES=8-11,13-16 \
  bash /mnt/c/Dev/houfin-range-model/.worktrees/route-variance/research/bin/local_takeover_run.sh \
  $SP/fixattr/offset_margin.py /mnt/e/Datasets/houfin/grid54/sandbox/SCREEN/offset_margin.npz \
  CORR=/mnt/e/Datasets/houfin/grid54/sandbox/SCREEN/fits/KAJR5_final/best_params.npz \
  SD05=/mnt/e/Datasets/houfin/grid54/sandbox/ROLL/04_SCR_KAJR_SD05_F_gpu/seg1.npz
