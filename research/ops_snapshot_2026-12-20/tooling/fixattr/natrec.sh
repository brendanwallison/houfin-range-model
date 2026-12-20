#!/bin/bash
SP=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad; O=/mnt/e/Datasets/houfin/grid54/sandbox/SCREEN/natgrp_fin/rec; mkdir -p $O
export FF_CORES=8-11,13-16 FF_THREADS=8
bash $SP/finalfig_fp/run.sh $SP/fixattr/natgrp_rec.py /mnt/e/Datasets/houfin/grid54/sandbox/SCREEN/fits/KA_FP_F/best_params.npz KA_FP_F $O map > $O/cur.log 2>&1; echo "cur rc $?"; grep "==" $O/cur.log
bash $SP/finalfig_jr/run.sh $SP/fixattr/natgrp_rec.py /mnt/e/Datasets/houfin/grid54/sandbox/SCREEN/fits/KAJR5_final/best_params.npz KAJR5_final $O map > $O/jr.log 2>&1; echo "jr rc $?"; grep "==" $O/jr.log
