Q=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/cpuq/tasks_gpu
ls $Q | grep -E 'K02V|SPL0K02'
diff $Q/04_SCR_KAJR_HERRC270K02VS0Z_F_gpu.task $Q/04_SCR_KAJR_HERRC270K02VZS5K1S_F_gpu.task
diff $Q/04_SCR_KAJR_HERRC270K02VS0Z_F_gpu.task $Q/04_SCR_KAJR_HERRC270K02VZS5H10_F_gpu.task
diff $Q/04_SCR_KAJR_HERRC270K02VS0Z_F_gpu.task $Q/04_SCR_KAJR_HERRC270SPL0K02_F_gpu.task
