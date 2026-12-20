J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr
grep -h "START\|DONE" $J/*.log 2>/dev/null | sort | tail -5 | cut -c1-150
squeue -u bwa386 -o "%.10i %.12P %.8T %.10L %R"
