#!/bin/bash
S=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad; F=/mnt/e/Datasets/houfin/grid54/sandbox/SCREEN/fits/KAJR5_ALF
/home/breallis/houfin/venv/bin/python -c "
import numpy as np; p=dict(np.load('$F/best_params.npz')); print('n50_raw', float(p['n50_raw'])); p['log_inv_total']=np.asarray(-1.7227665977411035); np.savez('$F/best_params_pinned.npz',**p)"
export HOUFIN_FLOOR_N50=10 FF_CODE=$S/code_cand7jr5_fl FF_OVERLAY=$S/fixattr/OV_KA_mv_FP_newprior_alfree_local.json FF_CORES=24-28 FF_THREADS=5
nice -n 10 bash $S/finalfig_jr/run.sh readout.py --params $F/best_params_pinned.npz --label ALF > /mnt/e/Datasets/houfin/grid54/sandbox/FINALFIG_JR/readout_ALF.log 2>&1; echo "readout rc $?"
