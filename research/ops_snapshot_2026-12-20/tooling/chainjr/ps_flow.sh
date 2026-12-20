srun -p gpu-a100 -A DEB23008 --jobid=3677985 --overlap -t 0:03:00 -N1 -n1 bash -c 'ps -eo pid,ppid,etime,args | grep -E "flow|vi_task|advi" | grep -v grep | cut -c1-220; nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv' </dev/null
tail -3 /work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr/chain.log </dev/null
