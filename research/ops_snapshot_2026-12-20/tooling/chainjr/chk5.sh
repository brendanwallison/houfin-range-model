S=/scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_F_gpu
for f in $S/seg2.log; do grep '"iteration"' $f | sed -n '1p;5p;10p;20p;$p'; done
