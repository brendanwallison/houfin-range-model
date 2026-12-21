Q=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/cpuq/tasks_gpu
for a in FINDWNS05_F HERRC270SPL0K02_F HERRC270S10_F; do echo "$a: $(grep -oE 'HOUFIN_(LEAVE|POP_LEAVE|NATIVE_PRIOR)[A-Z_]*=[^ ;]*' $Q/04_SCR_KAJR_${a}_gpu.task | sort -u | tr '\n' ' ')"; done
