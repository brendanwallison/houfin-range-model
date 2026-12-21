Q=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/cpuq/tasks_gpu
grep -o "jr_fin[a-z0-9]*\.json\|OV_[A-Za-z0-9_]*\.json" $Q/04_SCR_KAJR_HERRC270_F_gpu.task $Q/04_SCR_KAJR_HERRC270_HO_gpu.task | sort | uniq -c
grep -o "SCR_KAJR_HERRC270[A-Z_]*" $Q/04_SCR_KAJR_HERRC270_F_gpu.task | sort | uniq -c
