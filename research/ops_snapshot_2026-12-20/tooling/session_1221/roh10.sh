S=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad; X=/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR; O=/mnt/e/Datasets/houfin/grid54/sandbox/ROLL/fdpts
scp -q -o ControlPath=~/.ssh/cm-tacc tacc:/scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_HERRC270K02VS0H10_F_gpu/seg2/best_params.npz $O/VS0H10_seg2.npz || exit 1
t=pt_VS0H10_s2
bash $S/fixattr/ro_one.sh HERRC270K02VS0H10 $O/VS0H10_seg2.npz $t 8-11,13-16,25-31 15 > $X/log_wrap_$t.txt 2>&1 &
( for n in $(seq 160); do [ -s $X/ro_$t.npz ] && break; sleep 5; done; sleep 20; pkill -f -- "run_$t( |$)" ) & wait
sed -i "s/^for nm,f in A:/A+=[('4f_k1','HERRC270K02VS0K1_F_seg1'),('4f_.1_mid','..\/ro_$t')]\nfor nm,f in A:/" /dev/null
/home/breallis/houfin/venv/bin/python - <<PY
src=open('$S/herr/ktime4f.py').read()
src=src.replace("('4f_final','HERRC270SPL0K02_F_seg4')]","('4f_final','HERRC270SPL0K02_F_seg4'),('4f_k1','HERRC270K02VS0K1_F_seg1'),('4f_.1_mid','PT')]").replace("np.load(F+'ro_roll_'+f+'.npz')","np.load(F+('ro_$t.npz' if f=='PT' else 'ro_roll_'+f+'.npz'))")
exec(src)
PY
