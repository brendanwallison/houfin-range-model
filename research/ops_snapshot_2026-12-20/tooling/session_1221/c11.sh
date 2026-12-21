Q=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/cpuq/tasks_gpu
cat $Q/04_SCR_KAJR_HERRC270_F_gpu.task | tr ' ' '\n' | grep -E "OV|ov/|INIT|init|SCALE|BASIS|SCR_KAJR" | head -20
echo ===HO; cat $Q/04_SCR_KAJR_HERRC270_HO_gpu.task | tr ' ' '\n' | grep -E "ov/|init|SCALE" | head
ls /work/07980/bwa386/ls6/houfin/research/takeover_claude/refit1202/finch/scr/ov/ | grep "jr_fin\b\|jr_fin.json\|HO_KA_mv_FP_jr_fin"
