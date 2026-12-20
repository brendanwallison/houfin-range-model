SC=/scratch/07980/bwa386/houfin_cpuq/SCR
for t in FINSD05_F FINDW05_F; do d=$SC/04_SCR_KAJR_${t}_gpu; s=$(ls -d $d/seg*/ | sort -V | tail -1); f=$(ls $s*.json | head -3 | tr '\n' ' '); echo "$t $s: $f"; grep -h '"objective"' $s/*.json | head -2; done
