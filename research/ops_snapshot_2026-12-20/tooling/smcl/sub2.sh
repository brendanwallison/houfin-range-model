cd /work/07980/bwa386/ls6/houfin/research/takeover_claude/hmc
md5sum smc_dwns_run.sh ../inits/smcdwns/DWNS_flowmean_init.npz </dev/null
sbatch --dependency=afterany:3696457 smc_dwns_leg.slurm dwns_i1 1 </dev/null 2>&1 | grep -i 'submitted'
sleep 3; squeue -u bwa386 --start -o '%i %P %j %T %S %E %R' </dev/null
