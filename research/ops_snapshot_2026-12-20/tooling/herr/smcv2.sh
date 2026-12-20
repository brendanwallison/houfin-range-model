B=/work/07980/bwa386/ls6/houfin/research/takeover_claude
grep -v "^DATA=\|^EXTRA=\|^export CODE" $B/hmc/smc_jr_run.sh | cut -c1-260
echo ======; grep -n -iE "cal|SMC_|mass|init" $B/hmc/smc_fin_run3.sh | cut -c1-220 | head -20
echo ======; grep -n -E "SMC_CAL|cal_s|CAL_IT" $B/hmc/laplace_fit_smc_pws11.py | head -12 | cut -c1-220
