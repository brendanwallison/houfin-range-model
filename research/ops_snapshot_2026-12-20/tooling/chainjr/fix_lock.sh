J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr; SC=/scratch/07980/bwa386/houfin_cpuq/SCR
ls -la $J/locks/04_SCR_KAJR_FINMDW01_F_gpu; cat $J/locks/04_SCR_KAJR_FINMDW01_F_gpu/* 2>/dev/null
ssh -o BatchMode=yes v330-009 'ps -eo pid,etime,args | grep -E "python|lane" | grep -v grep | cut -c1-200; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv' </dev/null
tail -3 $J/roll.log
