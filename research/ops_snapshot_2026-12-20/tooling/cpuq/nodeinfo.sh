#!/bin/bash
# run on TACC login: per running pool node, cores / load / memory / our fit processes
B=/work/07980/bwa386/ls6/houfin/research/takeover_claude
date; squeue -u bwa386 -h -t R -o "%i %j %N %L"
grep -E "START|END" $B/runs/cpuq/logs/lanes.log | tail -10 | cut -c1-110
for n in $(scontrol show hostnames $(squeue -u bwa386 -h -t R -n claude_cpuq -o %N)); do
  echo "== $n"
  ssh -o BatchMode=yes $n 'echo cores $(nproc); uptime; free -g | sed -n 2p; ps -u bwa386 -o pid,pcpu,rss,etime,args --sort=-rss | grep "[l]aplace" | awk "{printf \"%s cpu %s%% rss %.1fG %s\n\", \$1, \$2, \$3/1048576, \$4}"'
done
