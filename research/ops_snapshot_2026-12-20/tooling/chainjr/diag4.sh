J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr; SC=/scratch/07980/bwa386/houfin_cpuq/SCR
grep -E "3685198" $J/roll.log | tail -n 12 | cut -c1-230
echo ===; ls $SC/04_SCR_KAJR_FINMDW01_F_gpu/ $SC/04_SCR_KAJR_FINFKX_HO_gpu/; tail -n 25 $(ls -t $SC/04_SCR_KAJR_FINFKX_HO_gpu/*.log | head -1) | cut -c1-250
echo ===MDW; tail -n 15 $SC/04_SCR_KAJR_FINMDW01_F_gpu/seg1.log | cut -c1-250; cat $J/failed_04_SCR_KAJR_FINFKX_HO_gpu $J/failed_04_SCR_KAJR_FINMDW01_F_gpu 2>/dev/null
