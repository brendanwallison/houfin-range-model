Q=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/cpuq/tasks_gpu
for t in FINDWNS05_F FINDW05_F HERRC270S10_F HERRC270SPL0K02_F HERRC270K02VS0H25_F HERRC270K02VS0H0_HO; do echo "$t NO_WSEV=$(grep -v '^#' $Q/04_SCR_KAJR_${t}_gpu.task | grep -oE 'HOUFIN_NO_WSEV=[0-9]' | head -1)"; done
