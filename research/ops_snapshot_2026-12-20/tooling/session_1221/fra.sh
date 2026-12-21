S=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad; X=/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR; R=/mnt/e/Datasets/houfin/grid54/sandbox/ROLL; s=4FNA_seg1; t=t_$s; f=$R/fdpts/4FNA_final.npz
while pgrep -f '/fd_par\.sh' >/dev/null; do sleep 2; done
scp -q -o ControlPath=~/.ssh/cm-tacc tacc:/scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_4FNA_F_gpu/final_best_params.npz $f; export NREP=1
bash $S/fixattr/terms_one.sh 4FNA $f $t 8-11,13-19 10 > $X/log_wrap_$t.txt 2>&1 &
( for n in $(seq 300); do [ -s $X/rf_$t.json ] && grep -q '"T"' $X/rf_$t.json && break; sleep 3; done; sleep 2; pkill -f -- "run_$t( |$)" ) &
if [ ! -s $X/ro_roll_4FNA_F_seg1.npz ] && ! pgrep -f 'roll_4FNA_F_seg1' >/dev/null; then echo "ro_loop has not started it"; fi
wait; for n in $(seq 200); do [ -s $X/ro_roll_4FNA_F_seg1.npz ] && break; sleep 5; done; sleep 5
/home/breallis/houfin/venv/bin/python $S/fixattr/full_read.py 4FNA_F seg1 $s
