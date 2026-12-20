Q=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/cpuq; J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr
cp $J/order_extra $J/order_extra.bak_1218g
for s in F HO; do cp $J/staged/04_SCR_KAJR_FINNP05_${s}_gpu.task $Q/tasks_gpu/; done
sed -i 's/^FINKXPIN_F FINKXPIN_HO$/FINNP05_F FINNP05_HO\nFINKXPIN_F FINKXPIN_HO/' $J/order_extra; tail -3 $J/order_extra
