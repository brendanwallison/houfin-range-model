#!/bin/bash
S=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad
export FF_CODE=$S/code_cand7jr5_pin FF_OVERLAY=$S/fixattr/OV_KA_mv_FP_newprior_pin334_local.json FF_CORES=8-11,13-24 FF_THREADS=16
bash $S/finalfig_jr/run.sh readout.py --params /mnt/e/Datasets/houfin/grid54/sandbox/SCREEN/fits/KAJR5_PNJ/best_params_pinned.npz --label PNJ > /mnt/e/Datasets/houfin/grid54/sandbox/FINALFIG_JR/readout_PNJ.log 2>&1; echo "readout rc $?"
