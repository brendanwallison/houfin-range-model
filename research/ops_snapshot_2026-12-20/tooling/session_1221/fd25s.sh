S=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad; O=/mnt/e/Datasets/houfin/grid54/sandbox/ROLL/fdpts
scp -q -o ControlPath=~/.ssh/cm-tacc tacc:/scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_HERRC270K02VS0H25_F_gpu/final_best_params.npz $O/HERRC270K02VS0H25_final.npz || exit 1
md5sum $O/HERRC270K02VS0H25_final.npz
bash $S/herr/fd_par.sh HERRC270K02VS0H25 $O/HERRC270K02VS0H25_final.npz fd_K02VS0H25_final 8-11,13:5 14-19:6 20-24:5 2>&1 | tail -4
