S=/scratch/07980/bwa386/houfin_cpuq/SCR; J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr
grep -n "HO" $J/roll.log | tail -12 | cut -c1-260
cat $J/failed_*HO* 2>/dev/null
tail -25 $S/04_SCR_KAJR_MIX_HO_gpu/aborted_seg1_rc1.log
echo ======; tail -8 $S/04_SCR_KAJR_BOTH_HO_gpu/aborted_seg1_rc1.log
