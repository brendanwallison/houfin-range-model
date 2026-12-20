cd /mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad/chainjr || exit 1
{ cat patch_pars2.py; } | ssh -o BatchMode=yes -S ~/.ssh/cm-tacc tacc "cat > /work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr/patch_pars2.py" || exit 1
sed '/^cat > \$J\/patch_pars2.py$/d' pars2_stage.sh | ssh -o BatchMode=yes -S ~/.ssh/cm-tacc tacc bash -s
cd ../code_cand7jr5_flp && md5sum src/model/age_forward.py src/model/age_priors.py research/exp/invasion_sandbox/laplace_fit_diag.py research/exp/invasion_sandbox/natal_lik.py
