B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; J=$B/runs/jr; SCR=/scratch/07980/bwa386/houfin_cpuq/SCR
date; squeue -u bwa386 -o '%i %P %T %M %N' </dev/null | head -3
for t in F HO; do d=$SCR/04_SCR_KAJR_HERRC270SPL0K02_${t}_gpu; echo "== $t"; ls -la --time-style=+%H:%M $d 2>&1 | tail -n +2; for s in $d/seg*.log; do [ -e $s ] && { grep -vE '"iteration"' $s | grep -iE 'error|Traceback|init|start' | head -3 | cut -c1-200; tail -1 $s | cut -c1-150; }; done; done
ls $J/done 2>/dev/null | grep SPL0K02; grep -rl SPL0K02 $J/*.log 2>/dev/null | head; tail -5 $J/chain.log 2>/dev/null | cut -c1-200
