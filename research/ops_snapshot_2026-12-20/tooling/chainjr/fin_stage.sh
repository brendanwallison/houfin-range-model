H=tacc; S="ssh -o BatchMode=yes -S $HOME/.ssh/cm-tacc"; B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; SP=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad
$S $H "mkdir -p $B/inits/fin_stage" </dev/null
scp -o BatchMode=yes -o ControlPath=$HOME/.ssh/cm-tacc $SP/code_cand7jr5_fin/src/model/age_priors.py $SP/code_cand7jr5_fin/src/model/age_forward.py $SP/code_cand7jr5_fin/research/exp/invasion_sandbox/laplace_fit_diag.py /mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR/init_fin_KAJR.npz $H:$B/inits/fin_stage/
$S $H bash -s < $SP/chainjr/fin_stage_remote.sh
cd $SP/code_cand7jr5_fin; md5sum src/model/age_priors.py src/model/age_forward.py research/exp/invasion_sandbox/laplace_fit_diag.py | cut -c1-8
