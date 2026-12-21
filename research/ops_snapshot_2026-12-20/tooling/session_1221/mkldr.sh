J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr; Q=${J%/jr}/cpuq/tasks_gpu; SCR=/scratch/07980/bwa386/houfin_cpuq/SCR; p=04_SCR_KAJR_
a=$Q/${p}FINDWNS05_F_gpu.task; b=$J/staged/${p}FINDWNS05SW_F_gpu.task
sed -e "1s|.*|# 12-21 FINDWNS05SW F = the leader, unchanged, started from the four-field no-error-field solution (high juvenile survival / low fecundity); second-solution test|" -e 's/FINDWNS05_/FINDWNS05SW_/g' -e "s|^INIT=.*|INIT=\"$SCR/LDRSW_start.npz\"|" $a > $b
bash -n $b && diff $a $b; grep -E '^(OV|MAXIT)=' $b; grep -c perturb_next $b
