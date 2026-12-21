B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; Q=$B/runs/cpuq/tasks_gpu; J=$B/runs/jr
cp $J/order_extra $J/order_extra.bak_1220g
for v in H10 K15; do n=04_SCR_KAJR_HERRC270K02V${v}_F_gpu; mv $Q/$n.task.stage $Q/$n.task; cp $Q/$n.task $J/staged/$n.task; done
sed -i '1s/HERRC270K02VP05_F HERRC270SPL0K02M1_F/HERRC270K02VP05_F HERRC270K02VH10_F HERRC270K02VK15_F HERRC270SPL0K02M1_F/' $J/order_extra
head -1 $J/order_extra | cut -c1-230
