SC=/scratch/07980/bwa386/houfin_cpuq/SCR
for r in MS85 MS100; do echo "== $r"; f=$(ls $SC/04_SCR_KAJR_${r}_F_gpu/seg1/*.log 2>/dev/null | head -1); [ -z "$f" ] && f=$SC/04_SCR_KAJR_${r}_F_gpu/seg1.log; grep -aE "^ *it|iter|loss|obj" $f 2>/dev/null | tail -3; done
