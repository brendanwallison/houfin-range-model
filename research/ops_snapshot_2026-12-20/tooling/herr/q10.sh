J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr; Q=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/cpuq
for t in VIDWNS_FL1 VIDWNS_FL2 VIDWNS_MF1 VIDWNS_MF2; do echo "$t dep: $(cat $J/dep_$t 2>/dev/null)"; done
cat $Q/tasks_gpu/04_SCR_KAJR_VIDWNS_FL1_gpu.task 2>/dev/null | head -8
