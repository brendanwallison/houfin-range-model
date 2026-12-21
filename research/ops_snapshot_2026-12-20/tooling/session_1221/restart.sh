S=/scratch/07980/bwa386/houfin_cpuq/SCR
for x in 4FNC_F_gpu 4FNB_HO_gpu; do for s in seg1 seg2; do f=$S/04_SCR_KAJR_$x/$s.log; echo "== $x $s"; [ $s = seg1 ] && grep -oE '"iteration": [0-9]+, "objective": [0-9.]+' $f | tail -4 || grep -oE '"iteration": [0-9]+, "objective": [0-9.]+' $f | head -12; grep -oE '"(objective|total|fun|start_objective|f0|best)": [0-9.]+' $f | head -5; done; done
grep -oE '"stage": "[a-z_0-9]+"' $S/04_SCR_KAJR_4FNC_F_gpu/seg2.log | sort | uniq -c
tail -c 900 $S/04_SCR_KAJR_4FNC_F_gpu/seg1.log; ls -la --time-sync $S/04_SCR_KAJR_4FNC_F_gpu/seg1 2>/dev/null || ls -la $S/04_SCR_KAJR_4FNC_F_gpu/seg1 $S/04_SCR_KAJR_4FNC_F_gpu/seg2
