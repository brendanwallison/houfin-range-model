set -e
B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; Q=$B/runs/cpuq; JR=$B/runs/jr
[ -d $B/code_cand7jr5pin ] || cp -a $B/code_cand7jr5 $B/code_cand7jr5pin
md5sum $B/code_cand7jr5/src/model/age_priors.py
cp $JR/age_priors_pin.py $B/code_cand7jr5pin/src/model/age_priors.py; find $B/code_cand7jr5pin -name __pycache__ -prune -exec rm -rf {} +
md5sum $B/code_cand7jr5pin/src/model/age_priors.py
diff <(cd $B/code_cand7jr5; find . -type f -not -path '*__pycache__*' -exec md5sum {} + | sort -k2) <(cd $B/code_cand7jr5pin; find . -type f -not -path '*__pycache__*' -exec md5sum {} + | sort -k2) || true
OVD=$B/refit1202/finch/scr/ov
python3 - <<PY
import json
o=json.load(open('$OVD/OV_SCR_ddLw_c22_litad100_KA_mv_FP_jr.json'))
o['population_model']['pinned_sites']['native_leave_juv']=0.33407301653037014
json.dump(o,open('$OVD/OV_SCR_ddLw_c22_litad100_KA_mv_FP_jr_pnj334.json','w'),indent=2)
print(o['population_model']['pinned_sites'])
PY
T=$Q/tasks_gpu/04_SCR_KAJR_PNJ_F_gpu.task
sed -e "s#code_cand7jr5\"#code_cand7jr5pin\"#; s#code_cand7jr5/research#code_cand7jr5pin/research#; s#FP_jr.json#FP_jr_pnj334.json#; s#^INIT=.*#INIT=\"/scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_F_gpu/final_best_params.npz\"#; s#^RUNDIR=.*#RUNDIR=\"/scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KAJR_PNJ_F_gpu\"#; s#^MAXIT=.*#MAXIT=\"1500\"#" $Q/tasks_gpu/04_SCR_KAJR_F_gpu.task > $T
sed -i '1i # 12-14 under-movement test (user approved): corrected model with native juvenile leaving PINNED at the KA_FP_F value .334 (was .171 free); warm start = corrected F; code_cand7jr5pin = code_cand7jr5 + pinleave patch (age_priors l.2728)' $T
grep -v "^#" $T | grep -o 'CODE="[^"]*"\|PROG="[^"]*"\|OV="[^"]*"\|INIT="[^"]*"\|RUNDIR="[^"]*"\|MAXIT="[^"]*"'
nvidia-smi -L 2>/dev/null | head -1; ls $B/runs/gpuq | grep mvlock_c304
