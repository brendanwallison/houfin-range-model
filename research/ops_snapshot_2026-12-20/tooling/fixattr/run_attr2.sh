#!/bin/bash
# At job-1 iterate 1500 (five fixes): per-term jvp along survival/fecundity + movement coordinates, new vs old movement prior
SP=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad; D=$SP/fixattr
O=/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR; . $SP/screen/armcfg.sh; armcfg KA_FP_F || exit 3
export HOUFIN_SETTLE_PERPIECE=1 HOUFIN_PATH_FINE=1 HOUFIN_OOR_HINGE=1 HOUFIN_BBL_SAFELOG=1 HOUFIN_BAND_SETTLE=1
export HOUFIN_JUV_WHOLE_RENORM=1 HOUFIN_DISEASE_COHERENT=1 HOUFIN_BBL_RESYEAR=1 HOUFIN_BBL_K0=1 HOUFIN_SPINUP_RES_CARRY=1
export RF_JVP_NAMES=alpha_a,alpha_j,alpha_f,lk_q_juv,lk_q_ad,lk_shape_q_juv,lk_shape_q_ad,native_leave_juv,native_leave_ad,else_leave_juv,else_leave_ad,natk_dlog_common,natk_dlog_juv
PC=/mnt/e/Datasets/houfin/grid54/sandbox/SCREEN/fits/KAJR5_it1500/best_params.npz; K0=/mnt/e/Datasets/houfin/grid54/sandbox/RENORM_JUV/bbl_adult_marray_k0season.npz
( TAG=it1500_new RF_CODE=$SP/code_cand7jr5_test RF_OV=$D/OV_KA_mv_FP_newprior_local.json RF_BBL=$K0 RF_INIT=$PC RF_STAGES=jvp RF_CORES=17-23 RF_THREADS=7 bash $D/runrf_jvp.sh > $O/log_it1500_new.txt 2>&1; echo "it1500_new rc $?" >> $O/status2.txt ) &
( TAG=it1500_old RF_CODE=$SP/code_cand7jr5_test RF_OV=$OVL RF_BBL=$K0 RF_INIT=$PC RF_STAGES=jvp RF_CORES=24-31 RF_THREADS=8 bash $D/runrf_jvp.sh > $O/log_it1500_old.txt 2>&1; echo "it1500_old rc $?" >> $O/status2.txt ) &
wait; echo DONE2 >> $O/status2.txt
