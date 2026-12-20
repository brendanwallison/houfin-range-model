B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; J=$B/runs/jr; Q=$B/runs/cpuq/tasks_gpu
cp $J/staged/04_SCR_KAJR_HERRC270S25_{F,HO}_gpu.task $Q/ && sed -i '1s/^HERRC270K02_F HERRC270K02_HO$/HERRC270K02_F HERRC270S25_F HERRC270K02_HO HERRC270S25_HO/' $J/order_extra && head -2 $J/order_extra
ssh -n c301-004 "kill 212541 212538 212537; sleep 90; ps -eo pid,etime,args --cols 250 | grep -E 'timeout -s' | grep -v grep | cut -c1-200"
ls $J/locks/
