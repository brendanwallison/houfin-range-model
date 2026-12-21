#!/bin/bash
# wait for the SMCHF replay (hmc_plains.sh) to finish, then run COMBO_O2os locally (oracle path fixed 11-19 10:20)
# (replay already finished 10:40; wait loop removed)
C=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad/cpuq
S="ssh -S /home/breallis/.ssh/cm-tacc"; H=bwa386@ls6.tacc.utexas.edu; t=COMBO_O2os
$S $H "ls /work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/cpuq/done/02_COMBO_O2os_cpu" 2>/dev/null && { echo "CPU copy already done"; exit 0; }
R=/scratch/07980/bwa386/houfin_cpuq/MV/${t}_cpu; seg=$($S $H "ls -td $R/seg*/ | while read d; do [ -e \$d/best_params.npz ] && { echo \$d; break; }; done")
I=/mnt/e/Datasets/houfin/grid54/sandbox/LOCALRUN/init_${t}.npz; rsync -a -e "$S" $H:${seg}best_params.npz $I || exit 1
mv /mnt/e/Datasets/houfin/grid54/sandbox/LOCALRUN/$t /mnt/e/Datasets/houfin/grid54/sandbox/LOCALRUN/aborted_${t}_pathfail_1119 2>/dev/null
echo "$(date +%T) $t init from $seg (after replay)" >> $C/local_tasks.log
bash $C/local_task_combo.sh $t gpu 8-31 $I
