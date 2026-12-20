#!/bin/bash
# 12-18 v2: finalfig_jr readout for FIN / FINDW with the arm switches applied after run.sh's base unset (v1 lost NATK_SHAPE + FLOOR_N50)
S=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad; R=/mnt/e/Datasets/houfin/grid54/sandbox/ROLL
B="HOUFIN_FLOOR_N50=10 HOUFIN_NATK_SHAPE=1 HOUFIN_NATK_SHAPE_SD=0.1 HOUFIN_NO_DEPCAP=1 HOUFIN_NO_AGEPRIOR=1 HOUFIN_DROP_DEAD=1"
export FF_CODE=$S/code_cand7jr5_fin FF_OVERLAY=$S/fixattr/OV_KA_mv_FP_newprior_fin_local.json
( FF_EXPORT="$B" FF_CORES=25-29 FF_THREADS=5 nice -n 10 bash $S/finalfig_jr/run_arm.sh readout.py --params $R/04_SCR_KAJR_FIN_F_gpu/seg1.npz --label FIN > /mnt/e/Datasets/houfin/grid54/sandbox/FINALFIG_JR/readout_FIN.log 2>&1; echo "FIN rc $?" ) &
( FF_EXPORT="$B HOUFIN_DIS_NATW=1" FF_CORES=8-11 FF_THREADS=4 nice -n 10 bash $S/finalfig_jr/run_arm.sh readout.py --params $R/04_SCR_KAJR_FINDW_F_gpu/seg2.npz --label FINDW > /mnt/e/Datasets/houfin/grid54/sandbox/FINALFIG_JR/readout_FINDW.log 2>&1; echo "FINDW rc $?" ) &
wait
