S="ssh -o BatchMode=yes -S $HOME/.ssh/cm-tacc"; B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; SP=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad
scp -o BatchMode=yes -o ControlPath=$HOME/.ssh/cm-tacc $SP/code_cand7jr5_fin/src/model/age_priors.py tacc:$B/code_cand7jr5_fin/src/model/age_priors.py
md5sum $SP/code_cand7jr5_fin/src/model/age_priors.py | cut -c1-8
$S tacc bash -s <<'R'
B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; ST=$B/runs/jr/staged; md5sum $B/code_cand7jr5_fin/src/model/age_priors.py | cut -c1-8
for s in F HO; do sed -e 's#FINDW#FINNB#g' -e 's#HOUFIN_DIS_NATW=1#HOUFIN_NO_BNATIVE=1#' -e '1s#.*#&; FINNB instead: no native-lineage disease term (HOUFIN_NO_BNATIVE=1, user 12-17)#' $ST/04_SCR_KAJR_FINDW_${s}_gpu.task > $ST/04_SCR_KAJR_FINNB_${s}_gpu.task
 bash -n $ST/04_SCR_KAJR_FINNB_${s}_gpu.task && grep -o "HOUFIN_DROP_DEAD=1.*\|RUNDIR.*" $ST/04_SCR_KAJR_FINNB_${s}_gpu.task; done
R
