J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr
squeue -u bwa386 -o "%.10i %.12j %.10P %.8T %.10M %R" </dev/null
grep -E "START|END|DONE|FAIL|SCREEN" $J/roll.log | tail -25
