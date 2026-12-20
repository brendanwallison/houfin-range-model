Q=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/cpuq; J=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr
sed -i 's/^MAXIT="1500"/MAXIT="3000"/' $Q/tasks_gpu/04_SCR_KAJR_PNJ_F_gpu.task; grep ^MAXIT $Q/tasks_gpu/04_SCR_KAJR_PNJ_F_gpu.task
sed -i 's/plan2.py \$S\/04_SCR_KAJR_PNJ_F_gpu 1500/plan2.py $S\/04_SCR_KAJR_PNJ_F_gpu 3000/; s/PNJ start (native juvenile leaving pinned .334) on GPU1/PNJ continue to 3000 it on GPU1/' $J/pnj_node.sh; grep -c 3000 $J/pnj_node.sh
python3 $Q/plan2.py /scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_PNJ_F_gpu 3000 /scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_F_gpu/final_best_params.npz
ls /work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/gpuq | grep mvlock_c304
setsid nohup srun -p gpu-a100 -A DEB23008 --jobid=3677985 --overlap -t 8:30:00 -N1 -n1 bash $J/pnj_node.sh > $J/pnj_node2.out 2>&1 < /dev/null &
sleep 45; tail -1 $J/chain.log
grep -E '"(objective|bbl_nll|cbc_count_nll|marginal_obs|natal_juv_ll|natal_adult_ll|specimen_nll|nest|oor_cost|absence_cost|native_viable_cost)"' /scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_F_gpu/seg*/result.json | tail -11
