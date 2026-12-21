J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr
sed -i "1s/ HERRC270K02VZS5H10_F HERRC270K02VS0Z_F / HERRC270K02VS0Z_F HERRC270K02VZS5H10_F /" $J/order_extra; head -1 $J/order_extra | cut -c1-130
