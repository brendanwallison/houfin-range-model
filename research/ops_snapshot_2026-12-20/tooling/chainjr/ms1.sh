B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; Q=$B/runs/cpuq
grep -h "^OV\|^PROG\|^INIT\|^MAXIT\|^RUNDIR" $Q/tasks_gpu/04_SCR_KAJR_F_gpu.task; grep -o "CODE=[^ ]*" $Q/tasks_gpu/04_SCR_KAJR_F_gpu.task $Q/tasks_gpu/04_SCR_KAJR_SD05_F_gpu.task
md5sum $B/code_cand7jr5fl/src/model/age_priors.py $B/code_cand7jr5_fl/src/model/age_priors.py
df -h $B/inits | tail -1
