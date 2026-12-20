S="ssh -o BatchMode=yes -S $HOME/.ssh/cm-tacc tacc"; R=/mnt/e/Datasets/houfin/grid54/sandbox/ROLL/scr3; mkdir -p $R
for a in SPL0 AMP5 AMP5C; do $S "cat /scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_${a}_F_gpu/seg1/best_params.npz" </dev/null > $R/$a.npz; done; ls -la $R
