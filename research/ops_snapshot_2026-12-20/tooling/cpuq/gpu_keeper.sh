#!/bin/bash
# local loop: every 5 min keep >= 3 gpuq tasks pending on TACC (gpu_refill.sh on the login node)
C=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad/cpuq
while [ ! -e $C/STOP_GPU_KEEPER ]; do
  ssh -S /home/breallis/.ssh/cm-tacc bwa386@ls6.tacc.utexas.edu "bash /work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/cpuq/gpu_refill.sh 24" >> $C/gpu_keeper.log 2>&1
  sleep 180
done
