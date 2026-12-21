J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr; tail -4 $J/roll.log
ssh -o BatchMode=yes c301-001 "nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader; ps -eo etime,args | grep -E 'SPL0K02' | grep -v grep | cut -c1-160 | head -3" </dev/null
