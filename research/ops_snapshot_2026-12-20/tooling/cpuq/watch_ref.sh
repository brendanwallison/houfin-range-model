#!/bin/bash
# 11-19: watch 02_REF_* fits on the TACC pool. Mode "start": exit once >=1 REF fit logs an iteration (or a REF crash). Mode "done": exit on any new REF done marker or crash; 8 h max.
M=${1:-start}; S="timeout 120 ssh -S /home/breallis/.ssh/cm-tacc bwa386@ls6.tacc.utexas.edu"; Q=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/cpuq
d0=$($S "ls $Q/done | grep -v aborted | grep -c REF_"); c0last=$($S "grep -E \"REF_.* END\" $Q/logs/lanes.log | grep -vE \"rc (0|124)( |$)\" | tail -1"); t0=$(date +%s)
while [ $(( $(date +%s) - t0 )) -lt 28800 ]; do
  sleep 300
  o=$($S "cd /scratch/07980/bwa386/houfin_cpuq/MV; for d in 02_REF_*; do l=\$(ls -t \$d/seg*.log 2>/dev/null | head -1); [ -n \"\$l\" ] && echo \$d \$(grep -c iteration \$l) 0; done; echo D \$(ls $Q/done | grep -v aborted | grep -c REF_); grep -E \"REF_.* END\" $Q/logs/lanes.log | grep -vE \"rc (0|124)( |$)\" | tail -3") || continue
  crash=$(echo "$o" | grep ' END ' | grep -v "^$c0last\$" | tail -1)
  [ -n "$crash" ] && { echo "REF CRASH"; echo "$o"; exit 0; }
  if [ "$M" = start ]; then echo "$o" | awk '$1 ~ /REF/ && $2 > 0' | grep -q . && { echo "REF ITERATING"; echo "$o"; exit 0; }
  else d=$(echo "$o" | awk '/^D /{print $2}'); [ "${d:-0}" -gt "${d0:-0}" ] && { echo "REF DONE"; echo "$o"; exit 0; }; fi
done
echo "PERIODIC"; echo "$o"
