set -e
B=/work/07980/bwa386/ls6/houfin/research/takeover_claude
[ -d $B/code_cand7jr5_finm ] || cp -r $B/code_cand7jr5_fin $B/code_cand7jr5_finm
cd $B/code_cand7jr5_finm; tar xf /tmp/finm_files.tar; find . -name __pycache__ -prune -exec rm -rf {} + ; md5sum src/model/age_forward.py src/model/age_priors.py research/exp/invasion_sandbox/laplace_fit_diag.py research/exp/invasion_sandbox/natal_lik.py
cmp $B/code_cand7jr5_fin/src/model/age_fields.py src/model/age_fields.py && echo base-same
