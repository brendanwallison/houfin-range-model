J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr
echo "ROLL $(wc -l < $J/roll.log)"
squeue -u bwa386 -h -o "%i %T %j %N" </dev/null | sort | tr '\n' ';' | sed 's/^/SQ /'; echo
squeue -u bwa386 -h -t R -o "%N %j %L" </dev/null | awk '$2=="claude_roll"||$2=="claude_rsmall"||$2=="smc_dwns"' | while read n j L; do
  m=$(echo $L | awk -F'[-:]' '{if(NF==4)print $1*1440+$2*60+$3; else if(NF==3)print $1*60+$2; else print $1}')
  [ "$m" -lt 15 ] && { echo "TAIL $n ${m}min"; continue; }
  echo "GPU $n $(ssh -o BatchMode=yes -o ConnectTimeout=10 $n 'nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits' </dev/null | tr '\n' ',')"; done
