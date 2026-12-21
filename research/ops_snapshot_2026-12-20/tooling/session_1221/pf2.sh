B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; J=$B/runs/jr; Q=$B/runs/cpuq/tasks_gpu; SCR=/scratch/07980/bwa386/houfin_cpuq/SCR
D=$B/runs/cpuq/done
for t in $(head -1 $J/order_extra); do n=$(ls -d $D/*${t}* 2>/dev/null | tr '\n' ' '); echo "$t DONE=[${n}] task=$(ls $Q | grep -c "_${t}_gpu.task")"; done
d=$SCR/04_SCR_KAJR_HERRC270SPL0K02_F_gpu; ls -lat $d | head -20
grep -E "MAXIT" $Q/04_SCR_KAJR_HERRC270SPL0K02_F_gpu.task | head
grep SPL0K02_F $J/roll.log | tail -6
tail -c 600 $(ls -t $d/seg*/result.json $d/*result*.json 2>/dev/null | head -1) 2>/dev/null
grep -n "order_extra" $J/*.sh | head
