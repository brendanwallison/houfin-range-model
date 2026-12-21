# in-sample full read of the converged unsmoothed four-field model (SPL0K02_F seg4)
S=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad; X=/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR; R=/mnt/e/Datasets/houfin/grid54/sandbox/ROLL
while [ "$(pgrep -fc '/fd_par\.sh')" != 0 ]; do sleep 5; done
t=t_SPL0K02_s4
export NREP=1
bash $S/fixattr/terms_one.sh HERRC270SPL0K02 $R/fdpts/HERRC270SPL0K02_seg4.npz $t 8-11,13-16,25-31 15 > $X/log_wrap_$t.txt 2>&1 &
( for n in $(seq 100); do [ -s $X/rf_$t.json ] && break; sleep 5; done; sleep 3; pkill -f -- "run_$t( |$)" ) & wait
for n in $(seq 240); do [ -s $R/04_SCR_KAJR_HERRC270SPL0K02_F_gpu/seg4.md ] && break; sleep 5; done; sleep 5
/home/breallis/houfin/venv/bin/python $S/fixattr/full_read.py HERRC270SPL0K02_F seg4 SPL0K02_s4
