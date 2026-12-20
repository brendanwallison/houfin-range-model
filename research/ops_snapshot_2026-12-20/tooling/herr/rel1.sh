B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; J=$B/runs/jr; Q=$B/runs/cpuq/tasks_gpu
cp $J/staged/04_SCR_KAJR_HERRC270K02_{F,HO}_gpu.task $Q/ && cp $J/order_extra $J/order_extra.bak_1219k && sed -i '1s/^/HERRC270K02_F HERRC270K02_HO\n/' $J/order_extra && head -3 $J/order_extra; ls $Q | grep K02
