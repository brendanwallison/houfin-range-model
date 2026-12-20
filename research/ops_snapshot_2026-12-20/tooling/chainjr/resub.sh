J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr
cp $J/roll_up.sh $J/roll.sh && bash -n $J/roll.sh && grep -c "grep -v" $J/roll.sh
cd $J && which sbatch; sbatch rolldev.slurm; squeue -u bwa386 -h -n claude_roll -o "%i %T %P"
