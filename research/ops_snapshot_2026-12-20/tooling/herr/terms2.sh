X=/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR
bash /mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad/fixattr/terms_one.sh HERRC270K02 /mnt/e/Datasets/houfin/grid54/sandbox/ROLL/04_SCR_KAJR_HERRC270K02_F_gpu/seg2.npz t_C270K02_final 8-11 4 &
bash /mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad/fixattr/terms_one.sh HERRC270S25 /mnt/e/Datasets/houfin/grid54/sandbox/ROLL/04_SCR_KAJR_HERRC270S25_F_gpu/seg2.npz t_C270S25_final 13-16 4 &
for t in t_C270K02_final t_C270S25_final; do ( while [ ! -s $X/rf_$t.json ]; do sleep 30; done; sleep 5; pkill -f -- "run_$t( |$)"; echo "$t done" ) & done
wait
