B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; F=$B/runs/final
echo "== APC_FP task"; cat $B/runs/cpuq/tasks_gpu/04_SCR_APC_FP_gpu.task
echo "== gpu_task_j.sh"; cat $F/gpu_task_j.sh
echo "== HO result + F result"; head -c 300 /scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KA_FP_HO_gpu/seg*/result.json; echo; ls /scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KA_FP_F_gpu/
echo "== flow fp run dir"; ls /scratch/07980/bwa386/houfin_vi/runs/fp_flow2_s1/ | head; grep -n "VI_HOURS\|VI_STOP\|deadline\|time.time" $B/hmc/vi_fit.py | head
