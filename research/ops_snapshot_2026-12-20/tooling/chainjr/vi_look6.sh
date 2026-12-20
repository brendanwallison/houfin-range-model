R=/scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_FINDWNS05_F_gpu
grep -a -m2 "drop_dead_tail\|smc_fix_tail" $R/seg1.log $R/seg1/*.log 2>/dev/null | cut -c1-400
ls $R/seg1 | head
md5sum $R/final_best_params.npz
