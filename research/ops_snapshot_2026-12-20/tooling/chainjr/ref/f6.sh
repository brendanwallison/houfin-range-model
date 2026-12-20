B=/work/07980/bwa386/ls6/houfin/research/takeover_claude
cd $B && tar cf - runs/cpuq/tasks_gpu/04_SCR_KA_FP_F_gpu.task runs/cpuq/tasks_gpu/04_SCR_KA_FP_HO_gpu.task runs/cpuq/tasks_gpu/04_SCR_APC_FP_gpu.task hmc/vi_task_fp.sh hmc/smc_fp_run.sh | base64 -w0
