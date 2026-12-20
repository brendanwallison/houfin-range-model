B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; Q=$B/runs/cpuq; OVD=$B/refit1202/finch/scr/ov
python3 - <<'PY' </dev/null
import json
ovd='/work/07980/bwa386/ls6/houfin/research/takeover_claude/refit1202/finch/scr/ov/'
d=json.load(open(ovd+'OV_SCR_ddLw_c22_litad100_KA_mv_FP_jr.json')); pm=d['population_model']; ps=pm['pinned_sites']
assert abs(ps['n50_raw']+3.756179450393213)<1e-12 and abs(pm['capacity_floor_internal']-0.011551952317975496)<1e-15, (ps,pm['capacity_floor_internal'])
ps['n50_raw']=-3.0514135951980825; pm['capacity_floor_internal']=0.023103904635950998
pm['_al2_comment']='12-14 doubled-Allee arm (user approved): n50 2x pinned (route counts .0231 -> .0462), capacity floor doubled to keep 10 x n50.'
json.dump(d,open(ovd+'OV_SCR_ddLw_c22_litad100_KA_mv_FP_jr_al2.json','w'),indent=2); print('overlay ok', ps)
PY
T=$Q/tasks_gpu/04_SCR_KAJR_F_gpu.task; N=$Q/tasks_gpu/04_SCR_KAJR_AL2_F_gpu.task
{ echo "# 12-14 doubled-Allee arm (user approved): corrected model JR with n50 doubled (n50_raw -3.0514) and capacity_floor_internal doubled (10 x n50); warm start = corrected F final"; grep -v '^OV=\|^INIT=\|^MAXIT=\|^RUNDIR=' $T; echo "OV=\"$OVD/OV_SCR_ddLw_c22_litad100_KA_mv_FP_jr_al2.json\""; echo 'INIT="/scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_F_gpu/final_best_params.npz"'; echo 'MAXIT="3000"'; echo 'RUNDIR="/scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_AL2_F_gpu"'; } > $N
grep -E '^(export CODE|PROG|OV|INIT|MAXIT|RUNDIR)=?' $N | cut -c1-200
ls /scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_F_gpu/final_best_params.npz /scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_AL2_F_gpu </dev/null 2>&1
sed -e 's/PNJ/AL2/g; s/pnj/al2/g; s/native juvenile leaving pinned .334/doubled Allee n50/; s/04_SCR_KAJR_AL2_F_gpu 1500/04_SCR_KAJR_AL2_F_gpu 3000/; s/continue to 3000 it on GPU1/start (doubled Allee n50 + floor) on GPU1/' $B/runs/jr/pnj_node.sh > $B/runs/jr/al2_node.sh; cat $B/runs/jr/al2_node.sh
ls $B/runs/gpuq | grep mvlock </dev/null
