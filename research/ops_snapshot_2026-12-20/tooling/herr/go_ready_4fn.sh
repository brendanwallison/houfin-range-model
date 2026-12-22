#!/bin/bash
# go_ready_4fn.sh REFTAG INITTAG K (ledger 1276): upload the chosen reference + start to inits/smc4fn, set SMC_K, touch READY
S=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad; V=/mnt/e/Datasets/houfin/grid54/sandbox/VI_4FN
REF=${1:?}; INI=${2:?}; K=${3:?}; I=/work/07980/bwa386/ls6/houfin/research/takeover_claude/inits/smc4fn; H=/work/07980/bwa386/ls6/houfin/research/takeover_claude/hmc
scp -q -o ControlPath=~/.ssh/cm-tacc $V/4FN_smcref_$REF.npz tacc:$I/4FN_smcref_flowmean.npz || exit 1
scp -q -o ControlPath=~/.ssh/cm-tacc $V/4FN_${INI}_init.npz tacc:$I/4FN_flowmean_init.npz || exit 1
ssh -o BatchMode=yes -S ~/.ssh/cm-tacc tacc "cd $I && md5sum 4FN_smcref_flowmean.npz 4FN_flowmean_init.npz && cp $H/smc_4fn_run.sh $H/smc_4fn_run.sh.bak_1222 && sed -i 's/SMC_K=[0-9]* /SMC_K=$K /' $H/smc_4fn_run.sh && grep -o 'SMC_K=[0-9]* ' $H/smc_4fn_run.sh && touch $I/READY && ls -la $I"
md5sum $V/4FN_smcref_$REF.npz $V/4FN_${INI}_init.npz
