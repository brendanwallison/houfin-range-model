X=/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR
bash /mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad/fixattr/terms_one.sh HERRC270SPL0 /mnt/e/Datasets/houfin/grid54/sandbox/ROLL/04_SCR_KAJR_HERRC270SPL0_F_gpu/seg1.npz t_C270SPL0_final 8-11 4 &
t=t_C270SPL0_final; ( while [ ! -s $X/rf_$t.json ]; do sleep 30; done; sleep 5; pkill -f -- "run_$t( |$)"; echo "$t done" ) &
wait
