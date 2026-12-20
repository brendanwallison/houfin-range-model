#!/bin/bash
SP=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad; D=$SP/fixattr; X=/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR; V=/mnt/e/Datasets/houfin/grid54/sandbox/VI_DWNS
P=/mnt/e/Datasets/houfin/grid54/sandbox/ROLL/04_SCR_KAJR_FINDWNS05_F_gpu/seg1.npz
export RF_SIGMA=0.5; C="IMX_RUNNER=runrf_jvp_mts.sh RF_MT=0 IMX_STAGES=terms HOUFIN_FLOOR_N50=10 HOUFIN_NATK_SHAPE=1 HOUFIN_NATK_SHAPE_SD=0.1 HOUFIN_NO_DEPCAP=1 HOUFIN_NO_AGEPRIOR=1 HOUFIN_DROP_DEAD=1 HOUFIN_DIS_NATW=1 HOUFIN_NO_WSEV=1 IMX_CODE=code_cand7jr5_fin IMX_OV=OV_KA_mv_FP_newprior_fin_local.json"
run() { t=$1; shift; bash $D/intromix_run2.sh $t 23-27 5 $C "$@" & pid=$!; for i in $(seq 120); do [ -s $X/rf_$t.json ] && break; sleep 30; done; sleep 5; pkill -f -- "run_$t( |$)"; wait $pid; echo "$t done"; }
rm -f $X/rf_t_DWNS_apcsave.json $X/rf_t_DWNS_fmstart.json
run t_DWNS_apcsave IMX_INIT=$P HOUFIN_NATAL_APC_SAVE=$V/apc_dwns.npz
ls -la $V/apc_dwns.npz
run t_DWNS_fmstart IMX_INIT=$V/DWNS_flowmean_init.npz HOUFIN_NATAL_APC_LOAD=$V/apc_dwns.npz
