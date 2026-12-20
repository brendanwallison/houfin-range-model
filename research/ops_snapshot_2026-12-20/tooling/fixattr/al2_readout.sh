#!/bin/bash
set -e
S=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad; F=/mnt/e/Datasets/houfin/grid54/sandbox/SCREEN/fits/KAJR5_AL2; mkdir -p $F
R=/scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_AL2_F_gpu/seg1
scp -q -o ControlPath=~/.ssh/cm-tacc tacc:$R/best_params.npz $F/best_params.npz; scp -q -o ControlPath=~/.ssh/cm-tacc tacc:$R/result.json $F/result.json
/home/breallis/houfin/venv/bin/python -c "
import numpy as np; p=dict(np.load('$F/best_params.npz')); assert 'n50_raw' not in p
p['n50_raw']=np.asarray(-3.0514135951980825); p['log_inv_total']=np.asarray(-1.7227665977411035); np.savez('$F/best_params_pinned.npz',**p); print('pinned written')"
export FF_CODE=$S/code_cand7jr5_test FF_OVERLAY=$S/fixattr/OV_KA_mv_FP_newprior_al2_local.json FF_CORES=8-11,13-24 FF_THREADS=16
bash $S/finalfig_jr/run.sh readout.py --params $F/best_params_pinned.npz --label AL2 > /mnt/e/Datasets/houfin/grid54/sandbox/FINALFIG_JR/readout_AL2.log 2>&1; echo "readout rc $?"
