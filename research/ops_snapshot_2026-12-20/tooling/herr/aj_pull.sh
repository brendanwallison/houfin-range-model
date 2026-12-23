V=/mnt/e/Datasets/houfin/grid54/sandbox/VI_4FN/smc; T=${1:-now}
scp -q -o ControlPath=~/.ssh/cm-tacc tacc:/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/4fn/4fn_i1/smc_state.npz $V/smc_state_$T.npz && /home/breallis/houfin/venv/bin/python /mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad/smcl/aj_spread.py $V/smc_state_$T.npz
