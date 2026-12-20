B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; H=$B/hmc
ls $H | grep -i "pws9\|vi_fit\|vi_prep\|smc_jr"
P=$(ls $H/laplace_fit_smc_pws9.py 2>/dev/null || find $B/code_cand7jr5* -name laplace_fit_smc_pws9.py | head -1); echo $P
grep -n "HMC_TAIL_PRIOR\|def _maybe_reduce\|tail_prior" $P | head
sed -n "$(grep -n 'def _maybe_reduce' $P | cut -d: -f1),+30p" $P
grep -n "def build_target" -A40 $P | grep -n "tail" | head
sed -n 1880,1900p $B/code_cand7jr5_fin/research/exp/invasion_sandbox/laplace_fit_diag.py
grep -n "sys.path\|import laplace_fit_diag\|CODE" $H/vi_fit.py | head
