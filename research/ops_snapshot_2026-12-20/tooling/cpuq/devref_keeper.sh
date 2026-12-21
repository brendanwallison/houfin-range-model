#!/bin/bash
# 11-20: keep one gpu-a100-dev job (dev_ref.slurm, 2 h) submitted while any of its three _gpu reference fits is unfinished. <= 10 submissions.
S="timeout 120 ssh -S /home/breallis/.ssh/cm-tacc bwa386@ls6.tacc.utexas.edu"; Q=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/cpuq
C=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad/cpuq; n=0
while [ $n -lt 10 ] && [ ! -e $C/STOP_DEVREF ]; do
  sleep 600
  o=$($S "squeue -u bwa386 -h -n claude_devref -o %i | wc -l; ls $Q/done | grep -v aborted | grep -c 'REF_.*_gpu'") || continue
  j=$(echo "$o" | head -1); d=$(echo "$o" | tail -1)
  [ "${d:-0}" -ge 3 ] && { echo "$(date +%T) all three _gpu fits done"; exit 0; }
  if [ "${j:-1}" -eq 0 ]; then r=$($S "cd $Q && sbatch dev_ref.slurm 2>&1 | grep -E 'Submitted|rror'"); n=$((n+1)); echo "$(date +%T) resubmit $n: $r" >> $C/devref_keeper.log; fi
done
echo "keeper end ($n submissions)"
