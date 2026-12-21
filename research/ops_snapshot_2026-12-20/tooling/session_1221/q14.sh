B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; Q=$B/runs/cpuq/tasks_gpu; J=$B/runs/jr; n=04_SCR_KAJR_HERRC270K02VZS5H10_F_gpu
mv $Q/$n.task.stage $Q/$n.task; cp $Q/$n.task $J/staged/
cp $J/order_extra $J/order_extra.bak_1221d; sed -i '1s/ HERRC270K02VZS5R_F / HERRC270K02VZS5R_F HERRC270K02VZS5H10_F /' $J/order_extra; head -1 $J/order_extra | cut -c1-150
