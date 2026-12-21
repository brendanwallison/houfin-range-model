B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; Q=$B/runs/cpuq/tasks_gpu; J=$B/runs/jr; n=04_SCR_KAJR_HERRC270K02VZS5K1S_F_gpu
mv $Q/$n.task.stage $Q/$n.task; cp $Q/$n.task $J/staged/
sed -i '1s/ HERRC270K02VS0Z_F / HERRC270K02VS0Z_F HERRC270K02VZS5K1S_F /' $J/order_extra; head -1 $J/order_extra | cut -c1-150; squeue -u bwa386 -h -o "%i %j %T %S" | grep claude
