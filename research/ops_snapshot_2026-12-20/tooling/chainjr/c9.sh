f=/scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_NOWSEV_F_gpu/seg1.log
grep -a '"iteration"' $f | awk 'NR%25==1' | grep -oE '"(iteration|objective|grad_max)": [0-9.e+-]+' | paste - - - | tail -3
grep -aoE '"gradient_max": [0-9.]+' $f | tail -1
