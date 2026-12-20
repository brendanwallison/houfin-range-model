J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr; Q=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/cpuq
squeue -u bwa386 -n claude_roll -o "%.10i %.8T %.20S" </dev/null
grep -E "NOWSEV" $J/roll.log | tail -3
for t in $(grep -oE "^ORDER=\"[^\"]*" $J/roll.sh | cut -d'"' -f2) $(cat $J/order_extra); do [ -e $Q/done/04_SCR_KAJR_${t}_gpu ] || [ -e $Q/done/04_SCR_KAJR_${t}_gpu.task ] || echo -n "$t "; done; echo; ls $Q/done | grep -c KAJR; ls $J | grep screen_
