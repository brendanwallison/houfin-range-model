cd /mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad/fixattr
I=/mnt/e/Datasets/houfin/grid54/sandbox/ROLL/interim
scp -q -o ControlPath=~/.ssh/cm-tacc tacc:/scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_HERRC270_F_gpu/final_best_params.npz $I/HERRC270_final.npz
export FDN='manifold_factor[1],manifold_factor[4]' FDH='0.00001,0.0001,0.001'
bash fd_one.sh HERRC270 $I/HERRC270_final.npz HERRC270F_fd 8-11,13-31 23
