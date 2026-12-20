SCR=/scratch/07980/bwa386/houfin_cpuq/SCR; J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr
for t in HERRC270SPL0_F HERRC270S10_F; do d=$SCR/04_SCR_KAJR_${t}_gpu; echo "== $t"; ls -la --time-style=+%m-%d_%H:%M $d $d/seg1 | grep -vE '^total' | head -20; grep -vE '"iteration"' $d/seg1.log | tail -4 | cut -c1-300; done
ls $J | head -30
