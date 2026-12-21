squeue -u bwa386 -o "%i %j %T %N %L" | grep -v pf_fits
for n in $(squeue -u bwa386 -h -t R -o "%N %j" | grep claude | awk '{print $1}'); do ssh -o StrictHostKeyChecking=no $n "nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader" | sed "s/^/$n /"; done
tail -6 /work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr/roll.log | cut -c1-230
