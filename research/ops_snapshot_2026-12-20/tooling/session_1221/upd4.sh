J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr; H=/work/07980/bwa386/ls6/houfin/research/takeover_claude/hmc
ls -la --time-style=+%H:%M $J/failed_* | tail -5; for f in $J/failed_*VIH*; do echo $f; cat $f; done
grep -n "SMC_REF_MAXITER\|ref_maxiter\|smc_ref_hessian\|for it in\|smc_mass" $H/vi_prep_mass_herr.py | head -30
cat $J/order_extra | head -5
