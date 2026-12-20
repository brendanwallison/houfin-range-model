B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; J=$B/runs/jr; SCR=/scratch/07980/bwa386/houfin_cpuq/SCR
wc -l $J/roll.o3696288; grep -E 'lane|start|done|rc|task' $J/roll.o3696288 | tail -25 | cut -c1-220
cat $J/order_extra | head -3
for t in HERRC270S10_F HERRC270S25_HO HERRC270SPL0_HO; do d=$SCR/04_SCR_KAJR_${t}_gpu; echo "== $t"; ls -t $d | head -4; f=$(ls -t $d/*/*.log $d/*.log 2>/dev/null | head -1); echo "$f"; tail -5 "$f" | cut -c1-220; done
