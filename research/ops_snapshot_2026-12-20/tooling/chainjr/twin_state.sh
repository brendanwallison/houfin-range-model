J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr; SC=/scratch/07980/bwa386/houfin_cpuq/SCR
ls $J | grep -E "FINDW(NS|SB)?05_HO"; ls $J/done* $J/failed_* 2>/dev/null | grep -E "FINDW" 
for t in FINDW05 FINDWNS05 FINDWSB05; do d=$SC/04_SCR_KAJR_${t}_HO_gpu; echo "$t: $(ls $d $d/seg1 | tr "\n" " ")"; grep -h "\"objective\"\|message" $d/seg1/result.json 2>/dev/null | tr "\n" " "; echo; done
grep -n "rc 124\|124)" $J/roll.sh | head -5
