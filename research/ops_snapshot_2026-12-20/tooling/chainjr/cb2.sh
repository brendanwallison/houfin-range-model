B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; cd $B
for t in code_cand7jr5fl code_cand7jr5_fls code_cand7jr5_flp code_cand7jr5flL code_cand7jr5_flsL code_cand7jr5_flL; do [ -d $t ] && echo "$t: $(cd $t/research/exp/invasion_sandbox; md5sum age_forward.py age_priors.py laplace_fit_diag.py natal_lik.py 2>/dev/null | cut -c1-8 | tr '\n' ' ')"; done
