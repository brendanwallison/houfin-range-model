J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr; grep -E "gpu[12] .*START" $J/roll.log | tail -3 | cut -c1-200
ssh -o BatchMode=yes c301-001 "ps -eo pid,etime,args | grep -E 'vi_fit|gpu_run' | grep -v grep | grep -oE '^ *[0-9]+ +[0-9:-]+|--out [^ ]+|VIH_[A-Z0-9_]+' | paste - - - | head" </dev/null
