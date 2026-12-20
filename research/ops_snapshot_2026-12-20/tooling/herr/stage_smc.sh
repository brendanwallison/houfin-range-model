V=/mnt/e/Datasets/houfin/grid54/sandbox/VI_DWNS; SP=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad; B=/work/07980/bwa386/ls6/houfin/research/takeover_claude
E="ssh -o BatchMode=yes -S $HOME/.ssh/cm-tacc"
$E tacc "mkdir -p $B/inits/smcdwns $B/runs/dwns" </dev/null
for f in DWNS_smcref_flowmean.npz DWNS_flowmean_init.npz apc_dwns.npz; do scp -q -o ControlPath=~/.ssh/cm-tacc $V/$f tacc:$B/inits/smcdwns/; done
scp -q -o ControlPath=~/.ssh/cm-tacc $SP/herr/smc_dwns_run.sh tacc:$B/hmc/smc_dwns_run.sh
md5sum $V/DWNS_smcref_flowmean.npz $V/DWNS_flowmean_init.npz $V/apc_dwns.npz $SP/herr/smc_dwns_run.sh | cut -c1-32
$E tacc "chmod +x $B/hmc/smc_dwns_run.sh; md5sum $B/inits/smcdwns/*.npz $B/hmc/smc_dwns_run.sh | cut -c1-32; ls $B/runs/jr/staged/04_SCR_KAJR_FINDWNS05_F_gpu.task" </dev/null
