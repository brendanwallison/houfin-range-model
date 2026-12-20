set -e
B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; Q=$B/runs/cpuq; J=$B/runs/jr
cp $J/order_extra $J/order_extra.bak_1218a
for s in F HO; do cp $J/staged/04_SCR_KAJR_FINMDW01_${s}_gpu.task $Q/tasks_gpu/; done
echo "FINMDW01_F FINMDW01_HO" >> $J/order_extra; tail -n 3 $J/order_extra; ls $Q/tasks_gpu/ | grep FINMDW01
