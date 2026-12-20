D=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad/fixattr; P=/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR/init_fin_KAJR.npz
X="IMX_RUNNER=runrf_jvp_mt.sh RF_MT=0 IMX_STAGES=terms IMX_INIT=$P IMX_CODE=code_cand7jr5_fin HOUFIN_NATK_SHAPE=1 HOUFIN_NATK_SHAPE_SD=0.1"
P3="HOUFIN_NO_DEPCAP=1 HOUFIN_NO_AGEPRIOR=1 HOUFIN_DROP_DEAD=1"
bash $D/intromix_run2.sh BIS_LT 8-11 4 $X IMX_OV=OV_KA_mv_FP_newprior_local_logtab.json &
bash $D/intromix_run2.sh BIS_BOTH 13-16 4 $X IMX_OV=OV_KA_mv_FP_newprior_fin_local.json &
bash $D/intromix_run2.sh BIS_P3 17-20 4 $X $P3 IMX_OV=OV_KA_mv_FP_newprior_local_lfloor.json &
wait
