S=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad; X=/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR; f=/mnt/e/Datasets/houfin/grid54/sandbox/ROLL/fdpts/4FNB_i1820.npz
scp -q -o ControlPath=~/.ssh/cm-tacc tacc:/scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_4FNB_F_gpu/seg1/best_params.npz $f || exit 1
bash $S/fixattr/ro_one.sh 4FNB $f pt_4fnb1820 8-11,13-19 10 > $X/log_wrap_pt_4fnb1820.txt 2>&1 &
bash $S/fixattr/terms_one.sh 4FNB $f t_4fnb1820 20-31 11 > $X/log_wrap_t_4fnb1820.txt 2>&1 &
for n in $(seq 270); do [ -s $X/ro_pt_4fnb1820.npz ] && grep -q '"T"' $X/rf_t_4fnb1820.json 2>/dev/null && break; sleep 2; done
sleep 8; ls -l $X/ro_pt_4fnb1820.npz $X/rf_t_4fnb1820.json
