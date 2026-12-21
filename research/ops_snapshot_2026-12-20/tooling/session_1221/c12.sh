Q=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/cpuq/tasks_gpu
grep -o "AGE_MODEL_CONFIG=[^ ]*\|--init [^ ]*\|INIT=[^ ]*" $Q/04_SCR_KAJR_HERRC270_F_gpu.task $Q/04_SCR_KAJR_HERRC270_HO_gpu.task
wc -c $Q/04_SCR_KAJR_HERRC270_F_gpu.task; head -c 600 $Q/04_SCR_KAJR_HERRC270_F_gpu.task
