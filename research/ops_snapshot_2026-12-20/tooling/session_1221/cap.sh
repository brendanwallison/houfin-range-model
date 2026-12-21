B=/work/07980/bwa386/ls6/houfin/research/takeover_claude
for n in VS0K1 VS0H10; do for d in $B/runs/cpuq/tasks_gpu $B/runs/jr/staged; do sed -i 's/^MAXIT="3000"/MAXIT="6000"/' $d/04_SCR_KAJR_HERRC270K02${n}_F_gpu.task; grep -H ^MAXIT $d/04_SCR_KAJR_HERRC270K02${n}_F_gpu.task | grep -o 'VS0.*'; done; done
