S=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad; f=/mnt/e/Datasets/houfin/grid54/sandbox/ROLL/fdpts/FINDWNS05SW_seg1.npz
scp -q -o ControlPath=~/.ssh/cm-tacc tacc:/scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_FINDWNS05SW_F_gpu/seg1/best_params.npz $f || exit 1; md5sum $f
bash $S/herr/fd_par.sh FINDWNS05SW $f fd_LDRSW_seg1 8-11,13-15:7 16-23:8 24-31:8 2>&1 | tail -4
