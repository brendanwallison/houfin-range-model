B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; J=$B/runs/jr; Q=$B/runs/cpuq/tasks_gpu
touch $B/runs/cpuq/done/04_SCR_KAJR_VIH_HERRS50_MF1_gpu $B/runs/cpuq/done/04_SCR_KAJR_VIH_HERRS50LO_MF1_gpu
for m in 1 2; do grep -E "^RUNDIR|^INIT|^# 12-20" $Q/04_SCR_KAJR_HERRC270SPL0K02M${m}_F_gpu.task | cut -c1-140; done
sleep 60; tail -6 $J/roll.log | cut -c1-200
