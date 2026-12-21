J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr
date; grep "2026-12-19_12" $J/roll.log | tail -5 | cut -c1-200
ssh -n c301-003 "ps -eo pid,etime,args | grep -E 'vi_|laplace|sleep' | grep -v grep | cut -c1-170; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader"
