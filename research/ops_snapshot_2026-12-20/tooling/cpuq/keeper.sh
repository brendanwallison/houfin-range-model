#!/bin/bash
# Local keeper for the TACC CPU pool (runs/cpuq): keeps one pool job pending behind the running one while tasks remain
# (TACC refuses sbatch from compute nodes; development QOS: 3 submitted incl. running). Never touches other jobs.
C=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad/cpuq
H=bwa386@ls6.tacc.utexas.edu; S="ssh -S /home/breallis/.ssh/cm-tacc"; Q=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/cpuq
while [ ! -e $C/STOP_KEEPER ]; do
  st=$($S $H "squeue -u bwa386 -p development -h -o '%i:%j:%T'; echo LEFT \$(ls $Q/tasks | sed 's/[.]task\$//' | sort | comm -23 - <(ls $Q/done | sort) | wc -l)" 2>/dev/null)
  if [ -n "$st" ]; then
    n=$(echo "$st" | grep -vc LEFT); left=$(echo "$st" | awk '/LEFT/{print $2}')
    pend=$(echo "$st" | grep -c "claude_cpuq:PENDING"); last=$(echo "$st" | grep claude_cpuq | cut -d: -f1 | sort -n | tail -1)
    echo "$(date +%T) jobs $n pool_pending $pend left $left last $last" > $C/keeper_status.txt
    if [ $n -lt 3 ] && [ $pend -eq 0 ] && [ "${left:-0}" -gt 0 ]; then
      dep=; [ -n "$last" ] && dep="--dependency=afterany:$last"
      r=$($S $H "cd $Q; sbatch $dep pool.sbatch 2>&1 | grep -E 'Submitted|error'"); echo "$(date) $dep $r" >> $C/keeper.log
    fi
  fi
  sleep 240
done
