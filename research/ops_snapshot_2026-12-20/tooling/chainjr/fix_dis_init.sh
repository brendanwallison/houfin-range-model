Q=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/cpuq; J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr; P=/scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_FINSD05_F_gpu/final_best_params.npz
md5sum $P | cut -c1-8
for a in ON2 CAP; do for f in $Q/tasks_gpu/04_SCR_KAJR_FIN${a}05_F_gpu.task $J/staged/04_SCR_KAJR_FIN${a}05_F_gpu.task; do sed -i "s#^INIT=.*#INIT=\"$P\"#" $f; grep "^INIT" $f; done; done
