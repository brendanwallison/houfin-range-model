B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; Q=$B/runs/cpuq; J=$B/runs/jr; OVD=$B/refit1202/finch/scr/ov
python3 $J/mk_f280.py $OVD/OV_SCR_ddLw_c22_litad100_KA_mv_FP_jr.json $OVD/OV_SCR_ddLw_c22_litad100_KA_mv_FP_jr_f280.json </dev/null
T=$Q/tasks_gpu/04_SCR_KAJR_F_gpu.task; N=$Q/tasks_gpu/04_SCR_KAJR_F280_F_gpu.task
{ echo "# 12-14 founders-280 arm on the corrected model (user agreed): pinned_sites.log_inv_total -1.7228 -> -1.9988; warm start = corrected F final"; grep -v '^OV=\|^INIT=\|^MAXIT=\|^RUNDIR=' $T; echo "OV=\"$OVD/OV_SCR_ddLw_c22_litad100_KA_mv_FP_jr_f280.json\""; echo 'INIT="/scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_F_gpu/final_best_params.npz"'; echo 'MAXIT="3000"'; echo 'RUNDIR="/scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_F280_F_gpu"'; } > $N
grep -E '^(PROG|OV|INIT|MAXIT|RUNDIR)=' $N | cut -c1-200
cat > $J/f280_node.sh <<'EON'
#!/bin/bash
# runs ON c304-001 inside job 3677985: waits for GPU 1 (doubled-Allee refit) to free, then founders-280 refit on GPU 1
. /work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr/jr_env.sh
G=$B/runs/gpuq; me=$(hostname -s); export SLURM_JOB_ID=3677985
jlog "F280 queued: waiting for GPU1 lock"
until mkdir $G/mvlock_${me}_1 2>/dev/null; do sleep 60; done
echo "f280 3677985 $(date +%s)" > $G/mvlock_${me}_1/who
jlog "F280 start (founders 280) on GPU1"
CUDA_VISIBLE_DEVICES=1 bash $Q/gpu_task_j.sh 04_SCR_KAJR_F280_F_gpu > $JR/F280.out 2>&1; r=$?
rm -rf $G/mvlock_${me}_1
jlog "F280 end rc $r $(python3 $Q/plan2.py $S/04_SCR_KAJR_F280_F_gpu 3000 $F_BEST)"
EON
cat $B/runs/gpuq/mvlock_c304-001_1/who </dev/null
