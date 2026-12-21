J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr; cp $J/order_extra $J/order_extra.bak_1220e
sed -i "1s/HERRC270SPL0K02_F HERRC270SPL0K02M1_F/HERRC270SPL0K02_F HERRC270K02VH25_F HERRC270K02VALL_F HERRC270SPL0K02M1_F/" $J/order_extra; head -1 $J/order_extra | cut -c1-170
