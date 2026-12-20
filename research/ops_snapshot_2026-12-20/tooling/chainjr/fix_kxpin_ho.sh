J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr; o=$J/staged/04_SCR_KAJR_FINKXPIN_HO_gpu.task
sed -i 's#^INIT=.*#INIT="/scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_FINKXPIN_F_gpu/final_best_params.npz"#' $o; grep "^INIT" $o
