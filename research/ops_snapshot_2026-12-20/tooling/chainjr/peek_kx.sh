Q=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/cpuq; J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr
f=$(ls $Q/tasks_gpu/04_SCR_KAJR_FINKX_F_gpu.task $J/staged/*FINKX_F* 2>/dev/null | head -1); echo "== $f"; cat $f
echo; cat $J/order_extra; ls $J/staged/
