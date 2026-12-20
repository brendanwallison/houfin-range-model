B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; Q=$B/runs/cpuq; J=$B/runs/jr
T=$Q/tasks_gpu/04_SCR_KAJR_HO_gpu.task; grep -E '^#' $T </dev/null | head -2 | cut -c1-250; grep -E '^(OV|INIT|MAXIT|RUNDIR)=' $T </dev/null
OV=$(grep '^OV=' $T </dev/null | cut -d'"' -f2); OV2=${OV%.json}_al2.json
python3 - "$OV" "$OV2" <<'PY'
import json,sys
d=json.load(open(sys.argv[1])); pm=d['population_model']; ps=pm['pinned_sites']
assert abs(ps['n50_raw']+3.756179450393213)<1e-12 and abs(pm['capacity_floor_internal']-0.011551952317975496)<1e-15
ps['n50_raw']=-3.0514135951980825; pm['capacity_floor_internal']=0.023103904635950998
pm['_al2_comment']='12-14 doubled-Allee withheld twin: n50 2x pinned, floor 10 x n50.'
json.dump(d,open(sys.argv[2],'w'),indent=2); print('ho overlay ok',sys.argv[2])
PY
N=$Q/tasks_gpu/04_SCR_KAJR_AL2_HO_gpu.task
{ echo "# 12-14 doubled-Allee WITHHELD twin: corrected HO task with n50 doubled + floor doubled; warm start = doubled-Allee full-data optimum (matched start)"; grep -v '^OV=\|^INIT=\|^MAXIT=\|^RUNDIR=' $T; echo "OV=\"$OV2\""; echo 'INIT="/scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_AL2_F_gpu/seg1/best_params.npz"'; echo 'MAXIT="3000"'; echo 'RUNDIR="/scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_AL2_HO_gpu"'; } > $N
grep -E '^(OV|INIT|MAXIT|RUNDIR)=' $N
sed -e 's/doubled-Allee refit/doubled-Allee withheld twin/; s/AL2/AL2HO/g; s/04_SCR_KAJR_AL2HO_F_gpu/04_SCR_KAJR_AL2_HO_gpu/g; s/al2 3677985/al2ho 3677985/' $J/al2_node.sh > $J/al2ho_node.sh; grep -E "gpu_task|jlog|mvlock" $J/al2ho_node.sh
ls $B/runs/gpuq </dev/null | grep mvlock_c304
