#!/bin/bash
# hojob_rc.sh LABEL PARAMS ARM(fp|jr) : withheld BBS rows (heldout_1115 scorer + route cells) -> SCREEN/heldout/LABEL{,_rows}.npz
SP=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad
. $SP/screen/armcfg.sh; L=$1; P=$2; ARM=$3; E=/mnt/e/Datasets/houfin/grid54/sandbox/SCREEN; mkdir -p $E/heldout $E/logs; armcfg KA_FP_HO
if [ $ARM = jr ]; then export HOUFIN_JUV_WHOLE_RENORM=1 HOUFIN_DISEASE_COHERENT=1 HOUFIN_BBL_RESYEAR=1 HOUFIN_BBL_K0=1 HOUFIN_SPINUP_RES_CARRY=1; CODE=$SP/code_cand7jr5_test; OV=${4:-$SP/fixattr/OV_KA_mv_HO_FP_newprior_local.json}
else CODE=$SCR_CODE; OV=$OVL; fi
[ -e $E/heldout/$L.npz ] && { echo "exists $L"; exit 0; }
cd /tmp; env TAKEOVER_CODE_ROOT=$CODE AGE_MODEL_CONFIG=$OV HOUFIN_AJ_MEMB_SAFE=1 HOUFIN_SMOOTH_KINKS=1 HOUFIN_CONC_AT_MU0= \
  HOUFIN_SETTLE_PERPIECE=1 HOUFIN_PATH_FINE=1 HOUFIN_OOR_HINGE=1 HOUFIN_BBL_SAFELOG=1 HOUFIN_BAND_SETTLE=1 SBX_DEVICE=cpu SBX_THREADS=${HO_THREADS:-8} SBX_CORES=${HO_CORES:-13-20} \
  bash /mnt/c/Dev/houfin-range-model/.worktrees/route-variance/research/bin/local_takeover_run.sh \
  $SP/heldout_1115/heldout_blocks_rows_rc.py $E/heldout $L=$P > $E/logs/ho_$L.log 2>&1
echo "$(date +%T) ho $L rc $? : $(grep 'held-out total' $E/logs/ho_$L.log)"
