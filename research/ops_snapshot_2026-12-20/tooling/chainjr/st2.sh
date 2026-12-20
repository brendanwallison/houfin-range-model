J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr; Q=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/cpuq
squeue -u bwa386 -n claude_roll -o "%.10i %.8T %.10M %.10L" </dev/null
ls $Q/tasks_gpu | grep KAJR; echo "-- done:"; ls $Q/done | grep KAJR | tr '\n' ' '; echo; cat $J/order_extra; ls $J | grep -E "screen_|failed_|lock" 
