#!/bin/bash
SP=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad; D=$SP/fixattr; X=/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR
R=/mnt/c/Dev/houfin-range-model
rm -rf $SP/code_repotest; cp -r $SP/code_cand7jr5_finherr $SP/code_repotest
rm -rf $SP/code_repotest/src $SP/code_repotest/config/age_model_config.json
cp -r $R/src $SP/code_repotest/src; cp $R/config/age_model_config.json $SP/code_repotest/config/
find $SP/code_repotest -name __pycache__ -prune -exec rm -rf {} +
P=/mnt/e/Datasets/houfin/grid54/sandbox/ROLL/04_SCR_KAJR_HERRC270SPL0_F_gpu/seg1.npz
FINE="HOUFIN_NATK_SHAPE=1 HOUFIN_NATK_SHAPE_SD=0.1 HOUFIN_NO_DEPCAP=1 HOUFIN_NO_AGEPRIOR=1 HOUFIN_DROP_DEAD=1 HOUFIN_DIS_NATW=1 HOUFIN_HERR=1 HOUFIN_HERR_BASIS=$X/herr_basis_c270.npz"
export RF_SIGMA=0.5; C="IMX_RUNNER=runrf_jvp_mts.sh RF_MT=0 IMX_STAGES=terms $FINE IMX_CODE=code_repotest"
bash $D/intromix_run2.sh t_REPOTEST 13-20 8 $C IMX_INIT=$P HOUFIN_HERR_SCALE=0.5 IMX_OV=OV_KA_mv_FP_newprior_finspl0k02_local.json &
( while [ ! -s $X/rf_t_REPOTEST.json ]; do sleep 30; done; sleep 5; pkill -f -- "run_t_REPOTEST( |$)"; echo "stopped" ) &
wait
echo OLD; cat $X/rf_t_C270SPL0K02_start.json; echo; echo NEW; cat $X/rf_t_REPOTEST.json
