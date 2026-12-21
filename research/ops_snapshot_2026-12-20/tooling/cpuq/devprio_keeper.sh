#!/bin/bash
# keep one dev_prio job queued/running until both native-leave GPU fits are done (<= 8 submissions). Never cancels anything.
S="timeout 120 ssh -S /home/breallis/.ssh/cm-tacc bwa386@ls6.tacc.utexas.edu"; Q=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/cpuq
C=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad/cpuq; n=0
while [ $n -lt 8 ]; do
  o=$($S "squeue -u bwa386 -h -p gpu-a100-dev | wc -l; ls $Q/done/02_NLV_a10_gpu $Q/done/02_NLV_a10_HO_gpu 2>/dev/null | wc -l") || { sleep 300; continue; }
  j=$(echo "$o" | head -1); d=$(echo "$o" | tail -1)
  [ "$d" = 2 ] && { echo "$(date +%T) both native-leave GPU fits done"; exit 0; }
  if [ "$j" = 0 ]; then r=$($S "cd $Q && sbatch dev_prio.slurm 2>&1 | grep -E 'Submitted|rror'"); n=$((n+1)); echo "$(date +%T) submit $n: $r" >> $C/devprio_keeper.log; fi
  sleep 600
done
echo "keeper end ($n submissions)"
