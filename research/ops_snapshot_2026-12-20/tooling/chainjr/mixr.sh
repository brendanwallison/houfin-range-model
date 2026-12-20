D=/scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_MIX_F_gpu/seg1
grep -E "\"(objective|gradient_max|gradient_l2|message|marginal_obs|cbc_count_nll|specimen_nll|natal_juv_ll|natal_adult_ll|nest|bbl_nll)\"" $D/result.json
grep -o "\"intro[^,]*" $D.log | tail -3
squeue -u bwa386 -o "%i %j %P %T %S" -h
