#!/bin/bash
S=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad; F=/mnt/e/Datasets/houfin/grid54/sandbox/SCREEN/fits/KAJR5_F280
/home/breallis/houfin/venv/bin/python -c "
import numpy as np; p=dict(np.load('$F/best_params.npz')); p['n50_raw']=np.asarray(-3.756179450393213); p['log_inv_total']=np.asarray(-1.9988); np.savez('$F/best_params_pinned.npz',**p)"
export FF_CODE=$S/code_cand7jr5_test FF_OVERLAY=$S/fixattr/OV_KA_mv_FP_newprior_f280_local.json FF_CORES=24-28 FF_THREADS=5
nice -n 10 bash $S/finalfig_jr/run.sh readout.py --params $F/best_params_pinned.npz --label F280 > /mnt/e/Datasets/houfin/grid54/sandbox/FINALFIG_JR/readout_F280.log 2>&1; echo "readout rc $?"
