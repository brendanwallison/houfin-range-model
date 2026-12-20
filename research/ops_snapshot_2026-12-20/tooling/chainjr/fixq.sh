B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; Q=$B/runs/cpuq; JR=$B/runs/jr
ls -la $Q/gpu_task_j.sh 2>&1 | head -1
[ -e $Q/gpu_task_j.sh ] || cp -p $B/runs/final/gpu_task_j.sh $Q/gpu_task_j.sh
md5sum $B/runs/final/gpu_task_j.sh $Q/gpu_task_j.sh
grep -n 'gpu_task_j\|\$F/\|runs/final' $JR/jr_job1.slurm $JR/jr_dev.slurm $JR/jr_job2.slurm | head
ls $B/runs/cpuq/plan2.py $B/runs/cpuq/gpu_run.sh
ls /scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_F_gpu/ 2>&1; tail -3 $JR/F_dev_3677994.out
tail -2 $JR/smoke_3677994.log | cut -c1-200
cd $JR && sbatch jr_dev.slurm 2>&1 | tail -1; squeue -u bwa386 -n claude_jrF,claude_jr1 -o "%.10i %.12j %.8T %.10L %.20R"
