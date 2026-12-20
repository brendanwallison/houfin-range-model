set -e
B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; Q=$B/runs/cpuq
for a in MIX NSH SD05 BOTH; do for s in F HO; do t=04_SCR_KAJR_${a}_${s}_gpu; test -e $Q/tasks_gpu/$t.task; test ! -e $Q/done/$t; test ! -e /scratch/07980/bwa386/houfin_cpuq/SCR/$t; done; done
echo checks ok
cd $B/runs/jr && sbatch arms.slurm && sbatch arms_both.slurm
squeue -u bwa386 -o "%.10i %.16P %.14j %.8T %.10l %R"
