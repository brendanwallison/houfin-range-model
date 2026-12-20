Q=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/cpuq/tasks_gpu
for A in F HO; do echo "== $A"; grep -oE "HOUFIN_NO_WSEV=1|HOUFIN_DIS_NATW=1|code_cand7jr5_[a-z]+|_jr_[a-z0-9]+\.json|sigma0 [0-9.]+|^INIT=.*" $Q/04_SCR_KAJR_FINDWNS05_${A}_gpu.task | sort -u; done
