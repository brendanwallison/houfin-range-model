# fr_any.sh ARM(HERRC270..) SEG : knife-edge test, then in-sample terms + full read. ARM_F readout comes from ro_loop
S=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad; X=/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR; R=/mnt/e/Datasets/houfin/grid54/sandbox/ROLL
A=$1; G=$2; s=${A#HERRC270}_$G
bash $S/fdseg.sh $A $G fd_$s
t=t_$s; export NREP=1
bash $S/fixattr/terms_one.sh $A $R/fdpts/${A}_$G.npz $t 8-11,13-16,25-31 15 > $X/log_wrap_$t.txt 2>&1 &
( for n in $(seq 100); do [ -s $X/rf_$t.json ] && break; sleep 5; done; sleep 3; pkill -f -- "run_$t( |$)" ) & wait
for n in $(seq 240); do [ -s $R/04_SCR_KAJR_${A}_F_gpu/$G.md ] && break; sleep 5; done; sleep 5
/home/breallis/houfin/venv/bin/python $S/fixattr/full_read.py ${A}_F $G $s
