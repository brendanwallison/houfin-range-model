J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr
grep -h "START\|DONE" $J/*.log 2>/dev/null | sort | tail -8 | cut -c1-130
n=$(squeue -h -j 3694404 -o %N); ssh -n -o BatchMode=yes $n "nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader"
ssh -n -o BatchMode=yes c316-009 "nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader"
