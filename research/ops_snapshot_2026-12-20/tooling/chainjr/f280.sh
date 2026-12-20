Q=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/cpuq
T=$(ls $Q/tasks_gpu/*RVFlow7_F_gpu.task* $Q/tasks_gpu/*RVFlo*_F_gpu.task* 2>/dev/null </dev/null | head -1); echo $T; grep -E '^#|^OV=' $T </dev/null | head -4 | cut -c1-300
OV=$(grep '^OV=' $T </dev/null | cut -d'"' -f2); grep -n '"log_inv_total"\|founder' $OV </dev/null | head -5 | cut -c1-250
grep -n '"log_inv_total"' /work/07980/bwa386/ls6/houfin/research/takeover_claude/refit1202/finch/scr/ov/OV_SCR_ddLw_c22_litad100_KA_mv_FP_jr.json </dev/null
