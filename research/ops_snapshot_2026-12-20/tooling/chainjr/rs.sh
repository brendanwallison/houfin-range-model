J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr; SC=/scratch/07980/bwa386/houfin_cpuq/SCR
squeue -u bwa386 -h -o "%i %j %P %T %S"
tail -30 $J/roll.o3685432 | cut -c1-200
grep -n "sbatch\|resubmit" $J/rolldev.slurm
grep -E "\"(gradient_max|message|marginal_obs|route_sd|sigma)\"" $SC/04_SCR_KAJR_SD05_F_gpu/seg1/result.json
