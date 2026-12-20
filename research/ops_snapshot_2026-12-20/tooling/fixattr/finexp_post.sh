#!/bin/bash
D=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad/fixattr; R=/mnt/e/Datasets/houfin/grid54/sandbox/ROLL
S="ssh -o BatchMode=yes -S $HOME/.ssh/cm-tacc tacc"
last=$($S "ls -d /scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_FINEXP_F_gpu/seg[0-9]* | grep -v log | sort -V | tail -1" </dev/null); n=$(basename $last)
P=$R/04_SCR_KAJR_FINEXP_F_gpu/$n.npz; echo "last $n"
while [ ! -s $P ]; do sleep 60; done; sleep 30
bash $D/terms_one.sh FINEXP $P t_FINEXP_F 8-11 4; echo "terms rc $?"
