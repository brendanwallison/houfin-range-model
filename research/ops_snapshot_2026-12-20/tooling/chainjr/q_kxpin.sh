Q=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/cpuq; J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr
cp $J/order_extra $J/order_extra.bak_1218f
for s in F HO; do cp $J/staged/04_SCR_KAJR_FINKXPIN_${s}_gpu.task $Q/tasks_gpu/; done
echo "FINKXPIN_F FINKXPIN_HO" >> $J/order_extra; tail -2 $J/order_extra
