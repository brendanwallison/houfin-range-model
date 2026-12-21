S=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad; X=/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR; R=/mnt/e/Datasets/houfin/grid54/sandbox/ROLL; s=K02VS0H0_seg2; t=t_$s; f=$R/fdpts/HERRC270K02VS0H0_final.npz
scp -q -o ControlPath=~/.ssh/cm-tacc tacc:/scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_HERRC270K02VS0H0_F_gpu/final_best_params.npz $f; export NREP=1
bash $S/fixattr/terms_one.sh HERRC270K02VS0H0 $f $t 8-11,13-31 23 > $X/log_wrap_$t.txt 2>&1 &
( for n in $(seq 300); do [ -s $X/rf_$t.json ] && grep -q '"T"' $X/rf_$t.json && break; sleep 3; done; sleep 2; pkill -f -- "run_$t( |$)" ) & wait
/home/breallis/houfin/venv/bin/python $S/fixattr/full_read.py HERRC270K02VS0H0_F seg2 $s
