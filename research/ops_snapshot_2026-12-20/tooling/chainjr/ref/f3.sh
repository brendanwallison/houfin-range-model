B=/work/07980/bwa386/ls6/houfin/research/takeover_claude
cd $B/hmc
echo "== who writes apc_fp / smcref_flowmean / flowmean_init"; grep -ln "apc_fp\|APC_SAVE\|smcref_flowmean\|flowmean_init" *.sh *.py 2>/dev/null
ls -la $B/inits/smcfin/ | grep -i fp
echo "== vi_prep_mass imports"; grep -n "^import\|^from\|laplace_fit" vi_prep_mass.py | head
echo "== vi_fit imports"; grep -n "^import\|^from\|laplace_fit\|VI_HOURS\|time_limit\|hours" vi_fit.py | head -30
