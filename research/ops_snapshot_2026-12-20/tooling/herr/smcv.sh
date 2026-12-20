B=/work/07980/bwa386/ls6/houfin/research/takeover_claude
ls -lt $B/hmc/ | grep -iE "smc|vi_" | head -25
for f in $(ls -t $B/hmc/laplace_fit_smc*.py | head -4); do echo "== $f"; head -12 $f | cut -c1-250; grep -n -iE "SMC_INIT|flow|VI_INIT|vi_draws|from_vi|init_draws" $f | head -8 | cut -c1-220; done
