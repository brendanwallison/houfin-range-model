B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; J=$B/runs/jr; Q=$B/runs/cpuq/tasks_gpu; p=04_SCR_KAJR_
for n in MF2 FL2; do sed -e 's/4fna/4fnc/g; s/vi_task_4fn\.sh/vi_task_4fnc.sh/; s/its first converged solution/its third-start solution (4FNC_F, leader)/' $J/staged/${p}VI4FN_${n}_gpu.task > $Q/${p}VI4FNC_${n}_gpu.task; bash -n $Q/${p}VI4FNC_${n}_gpu.task; cat $Q/${p}VI4FNC_${n}_gpu.task; done
echo VI4FNC_PREP > $J/dep_VI4FNC_MF2; echo VI4FNC_MF2 > $J/dep_VI4FNC_FL2
cp $J/order_extra $J/order_extra.bak_1221af; sed -i -E '1s/VI4FNC_FL1 /VI4FNC_FL1 VI4FNC_MF2 VI4FNC_FL2 /' $J/order_extra; head -1 $J/order_extra
