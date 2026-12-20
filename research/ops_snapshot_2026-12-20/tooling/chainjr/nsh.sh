SC=/scratch/07980/bwa386/houfin_cpuq/SCR; J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr
D=$SC/04_SCR_KAJR_NSH_F_gpu; [ -e $D/final_best_params.npz ] || cp -p $D/seg1/best_params.npz $D/final_best_params.npz; ls $D; ls $SC/04_SCR_KAJR_NSH_HO_gpu 2>/dev/null; cat $J/failed_04_SCR_KAJR_NSH_HO_gpu 2>/dev/null
grep -E "\"(gradient_max|message|marginal_obs|cbc_count_nll|natal_juv_ll|natal_adult_ll|specimen_nll|bbl_nll|nest)\"" $D/seg1/result.json
tail -3 $J/roll.log | cut -c1-200
