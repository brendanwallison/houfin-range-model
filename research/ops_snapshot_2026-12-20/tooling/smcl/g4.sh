B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; J=$B/runs/jr
cat $J/staged/04_SCR_KAJR_HERRC270SPL0K02_F_gpu.task | tr ' ' '\n' | grep -E '^--|perturb|INIT|ftol|factr|maxit' | head -40
grep -rn "factr\|ftol\|maxcor\|RELATIVE REDUCTION" $B/refit1202/finch/*.py 2>/dev/null | head -8
