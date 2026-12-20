for t in AMP5C_HO AMP5_HO; do f=$(ls /scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_${t}_gpu/seg*.log | sort -V | tail -1); echo "== $t $f"
grep -a '"iteration"' $f | awk 'NR%30==1' | grep -oE '"(iteration|objective|grad_max)": [0-9.e+-]+' | paste - - - | tail -3
grep -aoE '"gradient_max": [0-9.]+|"message": "[^"]+"' $f | tail -2; done
