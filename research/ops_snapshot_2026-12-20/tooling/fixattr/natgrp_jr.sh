#!/bin/bash
SP=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad
O=/mnt/e/Datasets/houfin/grid54/sandbox/SCREEN/natgrp_fin
bash $SP/finalfig_jr/run.sh $SP/screen/natgrp.py /mnt/e/Datasets/houfin/grid54/sandbox/SCREEN/fits/KAJR5_final/best_params.npz KAJR5_final $O map > $O/natgrp_KAJR5_final.log 2>&1
echo "rc $?"; grep "==" $O/natgrp_KAJR5_final.log
