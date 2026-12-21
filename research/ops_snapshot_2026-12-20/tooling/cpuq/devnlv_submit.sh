#!/bin/bash
# wait until no gpu-a100-dev job of ours is queued/running (QOS: one dev job), then submit dev_nlv.slurm once.
S="timeout 120 ssh -S /home/breallis/.ssh/cm-tacc bwa386@ls6.tacc.utexas.edu"; Q=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/cpuq
C=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad/cpuq
scp -q -o ControlPath=/home/breallis/.ssh/cm-tacc $C/dev_nlv.slurm bwa386@ls6.tacc.utexas.edu:$Q/dev_nlv.slurm || exit 1
for i in $(seq 1 200); do
  n=$($S "squeue -u bwa386 -h -p gpu-a100-dev | wc -l") || { sleep 300; continue; }
  if [ "$n" = 0 ]; then $S "cd $Q && sbatch dev_nlv.slurm"; exit 0; fi
  sleep 300
done
echo "gave up waiting"
