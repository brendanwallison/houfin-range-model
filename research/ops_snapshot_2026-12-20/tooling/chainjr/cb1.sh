B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; Q=$B/runs/cpuq; J=$B/runs/jr
for t in 04_SCR_KAJR_BOTH_F_gpu 04_SCR_KAJR_NSHF_F_gpu; do echo "=== $t"; f=$Q/tasks_gpu/$t.task; [ -f $f ] || f=$(ls $Q/tasks_gpu/*/$t.task $J/*$t* 2>/dev/null | head -1); echo $f; cat $f; done
echo "=== BOTH HO"; ls $Q/tasks_gpu/ $J | grep -i "BOTH\|NSHF"
cat $J/order_extra; ls $J | head -50
squeue -u bwa386 -o "%.10i %.20j %.8T %.10M %.6D %R" </dev/null
