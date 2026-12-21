#!/bin/bash
# 11-19 (user: "use any local resources"): run COMBO_O2os (diagnostic) on the local GPU, from the CPU copies' latest best_params.
C=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad/cpuq
S="ssh -S /home/breallis/.ssh/cm-tacc"; H=bwa386@ls6.tacc.utexas.edu
for t in COMBO_O2os; do
  R=/scratch/07980/bwa386/houfin_cpuq/MV/${t}_cpu; seg=$($S $H "ls -td $R/seg*/ | while read d; do [ -e \$d/best_params.npz ] && { echo \$d; break; }; done")
  I=/mnt/e/Datasets/houfin/grid54/sandbox/LOCALRUN/init_${t}.npz; rsync -a -e "$S" $H:${seg}best_params.npz $I || exit 1
  echo "$(date +%T) $t init from $seg" >> $C/local_tasks.log
  bash $C/local_task_combo.sh $t gpu 8-31 $I
done
# then resume the SMC Plains replay (skips completed draws)
cd /mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad/plains && RP_H=/mnt/e/Datasets/houfin/tacc_mirror_1116/SMC_hmcF RP_PFX=SMCHF RP_N=64 bash hmc_plains.sh > /mnt/e/Datasets/houfin/grid54/sandbox/LOCALRUN/smchf_replay_1119.log 2>&1
