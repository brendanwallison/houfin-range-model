S=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad; O=/mnt/e/Datasets/houfin/grid54/sandbox/ROLL/fdpts; f=$O/HERRC270K02VS0H0_snap2.npz
scp -q -o ControlPath=~/.ssh/cm-tacc tacc:/scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_HERRC270K02VS0H0_F_gpu/seg2/best_params.npz $f || exit 1; md5sum $f
bash $S/herr/fd_par.sh HERRC270K02VS0H0 $f fd_K02VS0H0_snap2 8-11,13-15:7 16-23:8 24-31:8 2>&1 | tail -4
