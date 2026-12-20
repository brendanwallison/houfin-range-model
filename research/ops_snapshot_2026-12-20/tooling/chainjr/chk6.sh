date
squeue -u bwa386 -o "%.10i %.14j %.8T %.10M %.10L %R"
B=/work/07980/bwa386/ls6/houfin; tail -6 $B/runs/jr/chain.log
S=/scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_F_gpu; grep '"iteration"' $S/seg2.log | tail -1 | cut -c1-120; grep -c '"iteration"' $S/seg2.log
cat $S/plan2 2>/dev/null | head -3; ls $S
grep -n "maxiter\|3000" /work/07980/bwa386/ls6/houfin/runs/cpuq/tasks_gpu/04_SCR_KAJR_F_gpu.task 2>/dev/null | head -3
