#!/bin/bash
# 12-18: FINSD01 full-data fit done (3,000 cap). Terms split at its own route SD (.1) and route-offset margins vs FIN (FIN tree + switches).
SP=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad; D=$SP/fixattr; R=/mnt/e/Datasets/houfin/grid54/sandbox/ROLL
P=$R/04_SCR_KAJR_FINSD01_F_gpu/seg1.npz
while [ ! -s $P ]; do sleep 60; done; sleep 30
FINE="HOUFIN_NATK_SHAPE=1 HOUFIN_NATK_SHAPE_SD=0.1 HOUFIN_NO_DEPCAP=1 HOUFIN_NO_AGEPRIOR=1 HOUFIN_DROP_DEAD=1"
( export RF_SIGMA=0.1; bash $D/intromix_run2.sh t_FINSD01_F 25-29 5 IMX_RUNNER=runrf_jvp_mts.sh RF_MT=0 IMX_STAGES=terms IMX_INIT=$P IMX_CODE=code_cand7jr5_fin $FINE IMX_OV=OV_KA_mv_FP_newprior_fin_local.json ); echo "terms rc $?"
. $SP/screen/armcfg.sh; armcfg KA_FP_F
export HOUFIN_JUV_WHOLE_RENORM=1 HOUFIN_DISEASE_COHERENT=1 HOUFIN_BBL_RESYEAR=1 HOUFIN_BBL_K0=1 HOUFIN_SPINUP_RES_CARRY=1 HOUFIN_FLOOR_N50=10 HOUFIN_NATK_SHAPE=1 HOUFIN_NATK_SHAPE_SD=0.1 HOUFIN_NO_DEPCAP=1 HOUFIN_NO_AGEPRIOR=1 HOUFIN_DROP_DEAD=1
cd /tmp; env TAKEOVER_CODE_ROOT=$SP/code_cand7jr5_fin AGE_MODEL_CONFIG=$SP/fixattr/OV_KA_mv_FP_newprior_fin_local.json HOUFIN_AJ_MEMB_SAFE=1 HOUFIN_SMOOTH_KINKS=1 HOUFIN_CONC_AT_MU0= \
  HOUFIN_SETTLE_PERPIECE=1 HOUFIN_PATH_FINE=1 HOUFIN_OOR_HINGE=1 HOUFIN_BBL_SAFELOG=1 HOUFIN_BAND_SETTLE=1 SBX_DEVICE=cpu SBX_THREADS=5 SBX_CORES=25-29 \
  bash /mnt/c/Dev/houfin-range-model/.worktrees/route-variance/research/bin/local_takeover_run.sh \
  $SP/fixattr/offset_margin.py /mnt/e/Datasets/houfin/grid54/sandbox/SCREEN/offset_margin_fin01.npz \
  FIN=$R/04_SCR_KAJR_FIN_F_gpu/seg1.npz FINSD01=$P > /mnt/e/Datasets/houfin/grid54/sandbox/SCREEN/offset_margin_fin01.log 2>&1; echo "margin rc $?"
