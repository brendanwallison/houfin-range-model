B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; J=$B/runs/jr; Q=$B/runs/cpuq/tasks_gpu
cp $J/staged/04_SCR_KAJR_HERRC270SPL0K02_{F,HO}_gpu.task $Q/
cp $J/order_extra $J/order_extra.bak_1220a
sed -i '1s/HERRC270S10_F/HERRC270S10_F HERRC270SPL0K02_F/; 1s/$/ HERRC270SPL0K02_HO/' $J/order_extra; head -1 $J/order_extra
ls $Q | grep SPL0K02; squeue -u bwa386 --start -o '%i %P %j %T %S' </dev/null
