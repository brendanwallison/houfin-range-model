J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr
grep -l "SPL0K02M[12]" $J/roll.log >/dev/null && grep "SPL0K02M[12]" $J/roll.log | tail -2 | cut -c1-150
sed -i '1s/ HERRC270SPL0K02M1_F HERRC270SPL0K02M2_F//' $J/order_extra; head -1 $J/order_extra | cut -c1-200
