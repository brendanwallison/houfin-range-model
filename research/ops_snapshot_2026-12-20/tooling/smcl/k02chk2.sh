SCR=/scratch/07980/bwa386/houfin_cpuq/SCR; d=$SCR/04_SCR_KAJR_HERRC270SPL0K02_F_gpu; J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr
grep -c '"iteration"' $d/seg1.log; grep -oE '"(iteration|objective|grad_l2|gnorm|stage)": [^,]*' $d/seg1.log | tail -25 | paste -sd' ' | cut -c1-1500
cat $d/seg1/result.json | head -c 1500; echo
grep SPL0K02 $J/roll.log | tail -5 | cut -c1-250
