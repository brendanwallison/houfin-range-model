J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr
cp $J/order_extra $J/order_extra.bak_1219t; sed -i '1s/ HERRC270K02_HO//; 1s/ HERRC270K02_F//' $J/order_extra; head -1 $J/order_extra; ls $J/locks </dev/null
