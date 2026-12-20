Q=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/cpuq
for a in AMP5 AMP5C; do f=$Q/tasks_gpu/04_SCR_KAJR_${a}_F_gpu.task; sed -i 's/^MAXIT="1000"/MAXIT="3000"/' $f; grep -H MAXIT $f $Q/tasks_gpu/04_SCR_KAJR_${a}_HO_gpu.task; done
grep -H MAXIT $Q/tasks_gpu/04_SCR_KAJR_SD05_F_gpu.task
