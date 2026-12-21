SCR=/scratch/07980/bwa386/houfin_cpuq/SCR; J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr
squeue -u bwa386 --start -o "%i %j %T %S %L"
for h in $(squeue -u bwa386 -t R -h -n claude_roll,claude_rsmall -o %N); do ssh -n -o BatchMode=yes $h "hostname -s; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader"; done
grep -E "START|DONE|END|FAILED" $J/roll.log | tail -6 | cut -c1-150
for l in $(ls -t $SCR/04_SCR_KAJR_*/seg*.log | head -5); do echo "== ${l#*KAJR_}"; grep -o '"iteration": [0-9]*, "objective": [0-9.]*' $l | tail -1; done
