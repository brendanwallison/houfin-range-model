Q=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/cpuq
cp -n $Q/pool.sbatch $Q/pool.sbatch.bak_4node_20261125
sed -i -e 's/^#SBATCH -N 4$/#SBATCH -N 1/' -e 's/^#SBATCH -n 4$/#SBATCH -n 1/' $Q/pool.sbatch
grep -E "^#SBATCH -[Nn] " $Q/pool.sbatch
scontrol update JobId=3614045 NumNodes=1 NumTasks=1 2>&1; squeue -u bwa386 -p development -o '%.10i %.12j %.8T %.5D %R'
