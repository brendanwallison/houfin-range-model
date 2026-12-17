#!/bin/bash
# vi_task.sh METHOD SEED [TAG] (12-03): one VI fit (vi_fit.py) on ONE A100 of a gpuq slot, with the target, code, overlay, env and
# arguments of the W3_R1 SMC (hmc/smc_run_final9.sh). Per-GPU lock as mv_solo.sh (mvlock_<host>_<i>); no free GPU -> requeue.
# VI_* variables in the environment pass through to vi_fit.py and into any requeued continuation (resumes from state.pkl).
# TERM (worker timeout / job end) -> TERM to python (state.pkl stays at its last checkpoint) and requeue. Python failure (rc != 0)
# is NOT requeued (no crash loops); see $OUT/run.log.
B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; G=$B/runs/gpuq; Q=$B/runs/cpuq; H=$B/hmc
M=${1:?}; SEED=${2:?}; TAG=${3:-${M}_s${SEED}}; VR=/scratch/07980/bwa386/houfin_vi; OUT=$VR/runs/$TAG; mkdir -p $OUT
me=$(hostname -s); TN=a_00006_vi_${TAG}.sh
ENVS="$(env | grep -E '^VI_' | grep -vE '^VI_(METHOD|DIR)=' | tr '\n' ' ')"
vlog() { echo "$(date '+%m-%d %T') $me $TAG $*" >> $VR/vi.log; }
requeue() { printf '#!/bin/bash\n%s bash %s/vi_task.sh %s %s %s\n' "$ENVS" $H $M $SEED $TAG > $G/pending/$TN; vlog "requeued ($1)"; }
[ -f $OUT/result.json ] && { vlog "already done"; exit 0; }
NG=$(nvidia-smi -L 2>/dev/null | grep -c GPU); GL=
for i in $(seq 0 $((${NG:-1}-1))); do
  used=$(nvidia-smi -i $i --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | tr -d ' ')
  [ "${used:-99999}" -gt 1500 ] && continue
  [ "${NG:-1}" -eq 1 ] && [ -d $G/mvlock_$me ] && continue
  if mkdir $G/mvlock_${me}_$i 2>/dev/null; then GL=$G/mvlock_${me}_$i; export CUDA_VISIBLE_DEVICES=$i; break; fi
done
[ -z "$GL" ] && { sleep 60; requeue "no free GPU on $me"; exit 0; }
echo "vi_$TAG ${SLURM_JOB_ID:-x} $(date +%s)" > $GL/who
export AGE_MODEL_CONFIG=$B/code_pws1122/ov/OV_SCR1125_IFDKW1_LEFF.json XLA_PYTHON_CLIENT_MEM_FRACTION=.90 CODE=$B/code_scr1128
export HOUFIN_SMOOTH_KINKS=1 HOUFIN_CONC_AT_MU0= HOUFIN_AJ_MEMB_SAFE=1
export HMC_TAIL_PRIOR=15:0:1,18:0:1,17:-5:3 SMC_FIX_TAIL='cbc_counts[3],natal.gamma_raw,natal.g_adult'
export VI_METHOD=$M VI_DIR=$OUT VI_MASS=${VI_MASS:-$VR/ref/W3_R1_smc_mass.npz} VI_SMC_FINAL=${VI_SMC_FINAL:-$VR/ref/W3_R1_smc_final.npz}
INIT=/scratch/07980/bwa386/houfin_cpuq/MV/04_S300_RO1_LEFF_gpu/seg1/best_params.npz
DATA="--range_absence $B/inits/oor1124/range_absence_oor150.npz --specimens $B/inits/oor1124/specimens_oor150.npz --specimen_counts --native_viable $B/inits/native_viable_cells_eco.npz --native_viable_scale .05 --cbc_counts $B/inits/oor1124/cbc_early_oor150.npz --cbc_count_mode latent --cbc_source bbl --cbc_bbl_pairs $B/inits/bbl_summer_winter_pairs_nozero.csv --cbc_drift lin --bbl $B/inits/bbl_adult_marray.npz --bbl_until 2024 --bbl_disease --cbc_include_holdout --drop_pseudozeros --oor $B/inits/oor1124/oor150_cells.npz --oor_weight 1.0 --oor_power 4"
NAT="--natal_gamma_fixed 0 --natal $B/inits/nucal/natal_records_mayjul_enc_noapr_nativeadult.npz --natal_form cell --natal_t_offset 1"
vlog "start gpu $CUDA_VISIBLE_DEVICES job ${SLURM_JOB_ID:-x} env: $ENVS"
nvidia-smi -i $CUDA_VISIBLE_DEVICES --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,noheader -l 60 > $OUT/gpumem_$(date +%s).csv 2>/dev/null & MP=$!
$Q/gpu_run.sh $H/vi_fit.py --hmc --fix_sigma --sigma0 1.0 $DATA $NAT --init $INIT --out $OUT/launch_$(date +%s) --seed $SEED --hmc_hours 1000 >> $OUT/run.log 2>&1 &
PY=$!
trap 'kill -TERM $PY 2>/dev/null; wait $PY; kill $MP 2>/dev/null; [ -f $OUT/result.json ] || requeue "terminated"; rm -rf $GL; exit 143' TERM
wait $PY; rc=$?
kill $MP 2>/dev/null; rm -rf $GL
vlog "end rc $rc result $( [ -f $OUT/result.json ] && echo yes || echo NO)"
exit $rc
