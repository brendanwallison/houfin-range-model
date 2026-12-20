SC=/scratch/07980/bwa386/houfin_cpuq/SCR
for r in AMP5_F AMP5C_F MIX82_F MIX_HO; do for s in $SC/04_SCR_KAJR_${r}_gpu/seg*.log; do echo "$r $(basename $s): $(grep -aoE 'perturb[^,]{0,30}' $s | head -2 | tr '\n' ' ') start=$(grep -a '"iteration": 1,' $s | grep -oE '"objective": [0-9.]+' | head -1)"; done; done
