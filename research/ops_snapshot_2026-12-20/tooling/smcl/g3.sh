B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; Q=$B/runs/cpuq/tasks_gpu
ssh -o BatchMode=yes c301-001 "nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader; ps -eo pid,etime,args | grep -E 'takeover|hojob|rf_|python' | grep -v grep | cut -c1-200 | head" </dev/null
ls $Q | head; echo; head -2 $B/runs/jr/order_extra 2>/dev/null; ls $B/runs/jr/ | grep -i order
tail -5 $B/runs/jr/roll.log 2>/dev/null
