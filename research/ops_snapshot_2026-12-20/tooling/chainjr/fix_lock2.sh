J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr
rm -f $J/locks/04_SCR_KAJR_FINMDW01_F_gpu/who && rmdir $J/locks/04_SCR_KAJR_FINMDW01_F_gpu && echo cleared
ls $J/failed_* 2>/dev/null | sed 's#.*/##'
grep -A3 "FINKX_HO_gpu FAILED" $J/roll.log | head -2; tail -20 /scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_FINKX_HO_gpu/seg2/*.log 2>/dev/null | grep -iE "error|memory" | tail -3
