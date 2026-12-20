cd /work/07980/bwa386/ls6/houfin/research/takeover_claude/hmc
md5sum smc_dwns_run.sh ../inits/smcdwns/*.npz </dev/null
A=$(sbatch --parsable smc_dwns_leg.slurm dwns_i1 1 </dev/null); echo A=$A
A2=$(sbatch --parsable --dependency=afterany:$A smc_dwns_leg.slurm dwns_i1 1 </dev/null); echo A2=$A2
sleep 5; squeue -u bwa386 --start -o '%i %P %j %T %S %R' </dev/null
