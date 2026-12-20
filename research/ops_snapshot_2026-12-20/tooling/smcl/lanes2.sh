B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; J=$B/runs/jr; SCR=/scratch/07980/bwa386/houfin_cpuq/SCR
date
ssh -o BatchMode=yes c301-003 nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader </dev/null
ssh -o BatchMode=yes c301-003 "nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader; ps -eo pid,etime,args | grep -E 'laplace_fit|vi_fit' | grep -v grep | grep -oE '^ *[0-9]+ +[0-9:-]+|--outdir [^ ]+|RUNDIR[^ ]*'" </dev/null
ls -t $J/logs | head -6
for f in $(ls -t $J/logs/* | head -4); do echo "== $f"; tail -4 $f | cut -c1-250; done
