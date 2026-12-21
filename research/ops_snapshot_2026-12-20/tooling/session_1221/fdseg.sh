#!/bin/bash
# fdseg.sh ARM(HERRC270...) SEG TAG : fetch a TACC segment and run the 3-direction knife-edge test
S=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad
O=/mnt/e/Datasets/houfin/grid54/sandbox/ROLL/fdpts; mkdir -p $O
scp -q -o ControlPath=~/.ssh/cm-tacc tacc:/scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_$1_F_gpu/$2/best_params.npz $O/$1_$2.npz || exit 1
bash $S/herr/fd_par.sh $1 $O/$1_$2.npz $3 8-11,13-15:7 16-23:8 24-31:8 2>&1 | tail -4
