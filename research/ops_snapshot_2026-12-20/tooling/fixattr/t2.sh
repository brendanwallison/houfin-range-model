D=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad/fixattr; R=/mnt/e/Datasets/houfin/grid54/sandbox/ROLL/scr3; export NREP=0
for a in NSH BOTH; do ssh -o BatchMode=yes -S ~/.ssh/cm-tacc tacc "cat /scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_${a}_F_gpu/seg1/best_params.npz" </dev/null > $R/${a}_F.npz; ls -la $R/${a}_F.npz; done
bash $D/terms_one.sh NSH $R/NSH_F.npz t_NSH_F 25-28 4 & bash $D/terms_one.sh BOTH $R/BOTH_F.npz t_BOTH_F 29-31 3 & wait
