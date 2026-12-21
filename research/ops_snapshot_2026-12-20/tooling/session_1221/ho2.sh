J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr
cp $J/order_extra $J/order_extra.bak_1220i
sed -i "1s/ HERRC270SPL0K02_HO[A-Za-z0-9_]*//g" $J/order_extra
grep -c "SPL0K02_HO" $J/order_extra
