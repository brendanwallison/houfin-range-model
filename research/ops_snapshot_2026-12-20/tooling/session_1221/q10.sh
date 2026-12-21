B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; J=$B/runs/jr
echo "stopped 12-20 23:40: 11-yr smoothing re-parked edge cells by iteration 340 (knife edge ratios 16-31; ledger 1179); lane to VZS5KF1" > $B/runs/cpuq/done/04_SCR_KAJR_HERRC270K02VZS11_F_gpu
cp $J/order_extra $J/order_extra.bak_1220k; sed -i '1s/ HERRC270K02VZS11_F / /' $J/order_extra; head -1 $J/order_extra | cut -c1-160
