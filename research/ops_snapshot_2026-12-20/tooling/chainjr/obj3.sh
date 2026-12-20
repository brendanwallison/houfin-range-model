SC=/scratch/07980/bwa386/houfin_cpuq/SCR
for t in FINSD05 FINDW05 FINDWNS05 FINDWSB05; do s=$(ls -d $SC/04_SCR_KAJR_${t}_F_gpu/seg*/ | sort -V | tail -1); echo "$t $(basename $s) $(grep -h "\"objective\"" $s/result.json) $(grep -hoE "\"message\": [^,]*" $s/result.json)"; done
