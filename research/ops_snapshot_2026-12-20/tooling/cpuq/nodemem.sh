#!/bin/bash
# TACC login: one line per running pool node: host mem_used_pct load1 ; then F <failed count> ; then recent _cpu ENDs with rc other than 0/124
Q=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/cpuq
for n in $(scontrol show hostnames $(squeue -u bwa386 -h -t R -n claude_cpuq -o %N) 2>/dev/null); do
  ssh -o BatchMode=yes -o LogLevel=ERROR $n 'echo $(hostname -s) $(free -m | awk "/^Mem/{print int(100*\$3/\$2)}") $(cut -d" " -f1 /proc/loadavg)' 2>/dev/null
done
echo F $(ls $Q | grep -c ^failed_)
grep "_cpu END" $Q/logs/lanes.log | tail -30 | grep -vE "rc (0|124)( |$)" | tail -3
