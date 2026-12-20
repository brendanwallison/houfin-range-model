B=/work/07980/bwa386/ls6/houfin/research/takeover_claude
grep -n "HMC_TAIL_PRIOR\|hmc_tail_prior\|def _maybe_reduce\|fix_tail" $B/code_cand7jr5_fin/research/exp/invasion_sandbox/laplace_fit_smc_pws9.py | head -20
grep -n "hmc_tail_prior\|tail_prior" $B/code_cand7jr5_fin/research/exp/invasion_sandbox/laplace_fit_diag.py | head
grep -n "DROP_DEAD" -r $B/code_cand7jr5_fin/research/exp/invasion_sandbox/*.py | head -5
echo === prep json JR; python3 -c "import json;d=json.load(open('/scratch/07980/bwa386/houfin_vi/runs/jr_prep/vi_prep.json'));print({k:(v if len(str(v))<300 else str(v)[:300]) for k,v in d.items()})" 2>&1 | head -30
ls /scratch/07980/bwa386/houfin_vi/runs/ | grep -i "jr\|fin"
grep -n "names\|tail" /scratch/07980/bwa386/houfin_vi/runs/jr_prep/run.log | head -20
