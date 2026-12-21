#!/bin/bash
SP=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad; X=/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR
V1=$(bash $SP/fixattr/vsany.sh HERRC270S10 FINDW05); V2=$(bash $SP/fixattr/vsany.sh HERRC270S10 FINDWNS05); echo "$V1"; echo "$V2"
bash $SP/fixattr/terms_one.sh HERRC270S10 /mnt/e/Datasets/houfin/grid54/sandbox/ROLL/04_SCR_KAJR_HERRC270S10_F_gpu/seg5.npz t_C270S10_final 8-11 4 &
t=t_C270S10_final; ( while [ ! -s $X/rf_$t.json ]; do sleep 30; done; sleep 5; pkill -f -- "run_$t( |$)"; echo "$t done" ) &
wait
cd $SP/fixattr && /home/breallis/houfin/venv/bin/python full_read.py HERRC270S10_F seg5 C270S10_final "$(printf '%s\n%s' "$V1" "$V2")"
