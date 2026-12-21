J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr; tail -3 $J/roll.log | cut -c1-170
ls -la $J/locks | grep -i S0H0; ls $J | grep failed_ | tail -4
ssh -n -o BatchMode=yes c301-002 'nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader; ps -eo pid,etime,args | grep roll | grep -v grep | cut -c1-150'
grep -n 'sleep\|order_extra' $J/roll.sh | head -30
