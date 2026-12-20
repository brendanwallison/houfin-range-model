f=/scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_MIX_HO_gpu/seg2.log
grep -a '"iteration"' $f | awk 'NR%40==1' | grep -oE '"(iteration|objective|grad_max)": [0-9.e+-]+' | paste - - - | tail -6
grep -aoE '"gradient_max": [0-9.]+|"message": "[^"]+"' $f | tail -2
