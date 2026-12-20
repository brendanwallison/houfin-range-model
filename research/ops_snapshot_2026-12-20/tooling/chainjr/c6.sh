Q=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/cpuq
for t in 04_SCR_KAJR_HO_gpu 04_SCR_KAJR_BOTH_HO_gpu 04_SCR_KAJR_MIX_HO_gpu; do echo "$t: $(grep -oE 'HOUFIN_[A-Z0-9_]+=[^ ]*' $Q/tasks_gpu/$t.task | sort | tr '\n' ' ')"; done
