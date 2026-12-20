B=/work/07980/bwa386/ls6/houfin/research/takeover_claude
for f in hmc/vi_task_fp.sh hmc/fp_after_pause.sh runs/cpuq/gpu_task.sh runs/cpuq/tasks_gpu/04_SCR_KA_FP_F_gpu.task runs/cpuq/tasks_gpu/04_SCR_KA_FP_HO_gpu.task; do echo "=================== $f"; cat $B/$f 2>&1 | head -80; done
ls $B/hmc | grep -i -E "fp|chain|vi_" | head -30
