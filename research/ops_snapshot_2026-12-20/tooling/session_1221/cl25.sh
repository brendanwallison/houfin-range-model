J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr; cp $J/order_extra $J/order_extra.bak_1221s
sed -i '1s/HERRC270K02VS0H25U_F //; 1s/HERRC270K02VS0H25_HO //; 1s/HERRC270K02VS0H25_F //' $J/order_extra; head -1 $J/order_extra | cut -c1-260; grep -c VS0H25 $J/order_extra; tail -1 $J/roll.log | cut -c1-120
