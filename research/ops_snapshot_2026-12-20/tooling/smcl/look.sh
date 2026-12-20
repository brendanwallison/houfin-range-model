B=/work/07980/bwa386/ls6/houfin/research/takeover_claude
find $B/hmc $B/runs/jr -maxdepth 2 -name '*job2*' </dev/null 2>/dev/null
echo ==== fpleg; cat $B/hmc/smc_fp_leg.slurm </dev/null
echo ==== dwns run; cat $B/hmc/smc_dwns_run.sh </dev/null
echo ==== queue; squeue -u bwa386 -o '%i %P %j %T %M %l %R %S' </dev/null
