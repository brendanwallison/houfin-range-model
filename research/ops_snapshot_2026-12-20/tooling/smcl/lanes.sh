B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; J=$B/runs/jr; Q=$B/runs/cpuq/tasks_gpu
date; squeue -u bwa386 -o '%i %P %j %T %M %S %N' </dev/null
for f in $J/locks/*; do [ -e "$f" ] && echo "lock $(basename $f): $(cat $f 2>/dev/null|head -2|tr '\n' ' ')"; done
ls -t $J/logs 2>/dev/null | head -5
ssh -o BatchMode=yes c301-003 nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader </dev/null
ssh -o BatchMode=yes c301-003 "ps -eo pid,etime,args | grep -E 'python|vi_fit|smc' | grep -v grep | cut -c1-220" </dev/null
