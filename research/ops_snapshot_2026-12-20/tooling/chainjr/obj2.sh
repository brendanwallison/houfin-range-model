SC=/scratch/07980/bwa386/houfin_cpuq/SCR
for t in FINSD01_F FINMDW01_F; do for s in $(ls -d $SC/04_SCR_KAJR_${t}_gpu/seg*/ | sort -V); do echo "$t $(basename $s) $(grep -h '"objective"' $s/result.json 2>/dev/null | head -1) $(grep -hoE '"(converged|stop_reason|message|n_iter|iterations)": [^,]*' $s/result.json 2>/dev/null | tr '\n' ' ')"; done; done
