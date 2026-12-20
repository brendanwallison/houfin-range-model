#!/bin/bash
# BBS per-row Laplace loss: current KA_FP_F (old code, switches off) vs job-1 five-fix iterate 1500 (new code, switches on, new movement prior)
SP=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad; R=$SP/finalfig_fp/run.sh
O=/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR; S=/mnt/e/Datasets/houfin/grid54/sandbox/SCREEN
( FF_MAP_PARAMS=$S/fits/KA_FP_F/best_params.npz FF_CORES=${C1:-8-11} FF_THREADS=4 bash $R $SP/finalfig_fp/bbs_laplace_rows.py $O/bbs_rows_KA_FP_F.npz > $O/bbs_rows_cur.log 2>&1; echo "cur rc $?" ) &
( export HOUFIN_JUV_WHOLE_RENORM=1 HOUFIN_DISEASE_COHERENT=1 HOUFIN_BBL_RESYEAR=1 HOUFIN_SPINUP_RES_CARRY=1
  FF_CODE=$SP/code_cand7jr5_test FF_OVERLAY=$SP/fixattr/OV_KA_mv_FP_newprior_local.json FF_MAP_PARAMS=$S/fits/KAJR5_it1500/best_params.npz FF_CORES=${C2:-13-16} FF_THREADS=4 bash $R $SP/finalfig_fp/bbs_laplace_rows.py $O/bbs_rows_KAJR5_it1500.npz > $O/bbs_rows_jr.log 2>&1; echo "jr rc $?" ) &
wait; echo BBSROWS_DONE
