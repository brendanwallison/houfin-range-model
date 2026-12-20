J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr; SC=/scratch/07980/bwa386/houfin_cpuq/SCR
cp -p $J/roll.sh $J/roll.sh.bak1216g && cp $J/roll_up.sh $J/roll.sh && bash -n $J/roll.sh && sed -n 19p $J/roll.sh
for a in MIX BOTH; do cp -p $SC/04_SCR_KAJR_${a}_F_gpu/seg1/best_params.npz $SC/04_SCR_KAJR_${a}_F_gpu/final_best_params.npz; rm -f $J/failed_04_SCR_KAJR_${a}_HO_gpu; ls $SC/04_SCR_KAJR_${a}_F_gpu; done
grep -E "\"(objective|gradient_max|message|iterations)\"" $SC/04_SCR_KAJR_BOTH_F_gpu/seg1/result.json
ls $SC/04_SCR_KAJR_MIX_HO_gpu $SC/04_SCR_KAJR_BOTH_HO_gpu
