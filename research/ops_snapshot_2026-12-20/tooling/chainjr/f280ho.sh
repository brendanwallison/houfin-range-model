B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; Q=$B/runs/cpuq; J=$B/runs/jr
T=$Q/tasks_gpu/04_SCR_KAJR_HO_gpu.task; OV=$(grep '^OV=' $T </dev/null | cut -d'"' -f2); OV2=${OV%.json}_f280.json
python3 $J/mk_f280.py $OV $OV2 </dev/null
N=$Q/tasks_gpu/04_SCR_KAJR_F280_HO_gpu.task
{ echo "# 12-15 founders-280 WITHHELD twin: corrected HO task with log_inv_total -1.9988; warm start = founders-280 full-data optimum (matched start)"; grep -v '^OV=\|^INIT=\|^MAXIT=\|^RUNDIR=' $T; echo "OV=\"$OV2\""; echo 'INIT="/scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_F280_F_gpu/seg1/best_params.npz"'; echo 'MAXIT="3000"'; echo 'RUNDIR="/scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_F280_HO_gpu"'; } > $N
grep -E '^(OV|INIT|RUNDIR)=' $N
cat > $J/f280ho_node.sh <<'EON'
#!/bin/bash
# runs ON c304-001 inside job 3677985: founders-280 withheld twin on GPU 2
. /work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/jr/jr_env.sh
G=$B/runs/gpuq; me=$(hostname -s); export SLURM_JOB_ID=3677985
mkdir $G/mvlock_${me}_2 2>/dev/null || { jlog "F280HO: GPU2 lock busy, not started"; exit 1; }
echo "f280ho 3677985 $(date +%s)" > $G/mvlock_${me}_2/who
jlog "F280HO start (founders 280 withheld twin) on GPU2"
CUDA_VISIBLE_DEVICES=2 bash $Q/gpu_task_j.sh 04_SCR_KAJR_F280_HO_gpu > $JR/F280HO.out 2>&1; r=$?
rm -rf $G/mvlock_${me}_2
jlog "F280HO end rc $r $(python3 $Q/plan2.py $S/04_SCR_KAJR_F280_HO_gpu 3000 $F_BEST)"
EON
setsid nohup srun -p gpu-a100 -A DEB23008 --jobid=3677985 --overlap -t 3:55:00 -N1 -n1 bash $J/f280ho_node.sh > $J/f280ho_node.out 2>&1 < /dev/null &
sleep 45; tail -2 $J/chain.log </dev/null
R=/scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_F280_F_gpu/seg1; python3 -c "
import json; r=json.load(open('$R/result.json')); print(r.get('message'))" </dev/null; tail -1 $R/trace.jsonl </dev/null | python3 -c "import json,sys; d=json.loads(sys.stdin.read()); print(d['iteration'], round(d['objective'],2), round(d['grad_max'],3))"
