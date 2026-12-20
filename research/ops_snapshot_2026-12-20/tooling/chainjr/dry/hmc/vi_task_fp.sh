#!/bin/bash
# vi_task_fp.sh (12-11): = vi_task_fin.sh for the calibration-field arm FP (persistence field): overlay KA_mv_FP, init 04_SCR_KA_FP_F MAP, mass FP_mass
# vi_task_fin.sh METHOD SEED [TAG] (12-10): FINAL candidate (weak A+B: NB2 + MV + A1 + B1 + ratio sd .5 + order sd .5), code/overlay/env/data = runs/cpuq/tasks_gpu/04_SCR_KA_MVA1B1RDw_F_gpu.task; built by mk_vi_fin.py from vi_task_pnk.sh (12-05): = vi_task_lgz.sh for the 12-05 candidate PNKL100 (POP base: LGz + population adult
# leaving prior; separate native / introduced kernels, SD 0.2 kernel prior; literature 54-km leaving modes; adult distance prior
# mode 100 km, kappa 8), i.e. the code / overlay / env / data of runs/cpuq/tasks_gpu/04_SCR_PNKL100_F_gpu.task, init = its MAP
# (VI_PNK_INIT -- a VI_ variable so requeues keep it -- default the PNKL100_F seg1 best_params; set it to a continuation when one exists). Mass file $VR/ref/FP_mass.npz.
# code / overlay / env / data arguments of runs/cpuq/tasks_gpu/04_SCR_LGz_F_gpu.task, init = its MAP (seg1/best_params.npz,
# objective 206,914.8). Same target convention as the W3_R1 SMC: SMC_FIX_TAIL holds the three flat tail coordinates (identical
# labels and values in this model), HMC_TAIL_PRIOR is kept for parity (all three of its slots are fixed, so it adds nothing).
# METHOD=prep: build the whitening reference ($VR/ref/FP_mass.npz) with vi_prep_mass.py (pws9's SMC prep: SMC_REF_MODE L-BFGS,
#   HVP Hessian, eigh, calibration) and stop; done marker = $OUT/vi_prep.json.
# Other METHODs: vi_fit.py with VI_MASS=$VR/ref/FP_mass.npz (no SMC particles: VI_SMC_FINAL unset); done marker = result.json.
# Per-GPU lock as vi_task.sh (+ stale-lock removal when the holder's Slurm job is gone). Requeue (fixes 12-03 lost runs):
#   - TERM to this shell -> TERM python, requeue (as vi_task.sh);
#   - python killed by a signal (rc 129..159, e.g. 143 when the slot's TERM reaches python but not this shell) -> requeue;
#   - SIGKILL of the whole slot (no shell code runs): $OUT/heartbeat is touched every 60 s; vi_pnk_check.sh (run at the start of
#     every vi_task_pnk.sh, or by hand / a watcher) requeues any lgz run with no done marker, no FAILED, a heartbeat > 15 min old and
#     no pending task.
# Python failure (rc 1..128) is NOT requeued (no crash loops): $OUT/FAILED + run.log.
B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; G=$B/runs/gpuq; Q=$B/runs/cpuq; H=$B/hmc
M=${1:?}; SEED=${2:?}; TAG=${3:-fp_${M}_s${SEED}}; VR=/scratch/07980/bwa386/houfin_vi; OUT=$VR/runs/$TAG; mkdir -p $OUT
me=$(hostname -s); PRI=a_00006; [ $M = prep ] && PRI=a_00005; PRI=${VI_QPRI:-$PRI}; TN=${PRI}_vi_${TAG}.sh   # VI_QPRI: requeue keeps the queue position
RES=$OUT/result.json; [ $M = prep ] && RES=$OUT/vi_prep.json
ENVS="$(env | grep -E '^VI_' | grep -vE '^VI_(METHOD|DIR|PREP_COPY)=' | tr '\n' ' ')"
vlog() { echo "$(date '+%m-%d %T') $me $TAG $*" >> $VR/vi.log; }
printf '#!/bin/bash\n%s bash %s/vi_task_fp.sh %s %s %s\n' "$ENVS" $H $M $SEED $TAG > $OUT/requeue_task.sh; echo $TN > $OUT/requeue_name
requeue() { cp $OUT/requeue_task.sh $G/pending/$TN; vlog "requeued ($1)"; }
[ -f $RES ] && { vlog "already done"; exit 0; }
rm -f $OUT/FAILED
NG=$(nvidia-smi -L 2>/dev/null | grep -c GPU); GL=
for i in $(seq 0 $((${NG:-1}-1))); do
  used=$(nvidia-smi -i $i --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | tr -d ' ')
  [ "${used:-99999}" -gt 1500 ] && continue
  [ "${NG:-1}" -eq 1 ] && [ -d $G/mvlock_$me ] && continue
  L_=$G/mvlock_${me}_$i
  if [ -d $L_ ]; then   # stale lock: holder's Slurm job no longer exists (slot killed before the lock was released)
    hj=$(awk '{print $2}' $L_/who 2>/dev/null)
    if [ -n "$hj" ] && [ "$hj" != x ] && [ "$hj" != "${SLURM_JOB_ID:-}" ] && [ -z "$(squeue -h -j $hj -o %i 2>/dev/null)" ]; then
      rm -rf $L_; vlog "removed stale lock $L_ (job $hj gone)"; fi
  fi
  if mkdir $L_ 2>/dev/null; then GL=$L_; export CUDA_VISIBLE_DEVICES=$i; break; fi
done
[ -z "$GL" ] && { sleep 60; requeue "no free GPU on $me"; exit 0; }
echo "vi_$TAG ${SLURM_JOB_ID:-x} $(date +%s)" > $GL/who
export AGE_MODEL_CONFIG=/work/07980/bwa386/ls6/houfin/research/takeover_claude/refit1202/finch/scr/ov/OV_SCR_ddLw_c22_litad100_KA_mv_FP.json XLA_PYTHON_CLIENT_MEM_FRACTION=.90
export CODE="/work/07980/bwa386/ls6/houfin/research/takeover_claude/code_cand5" HOUFIN_SMOOTH_KINKS=1 HOUFIN_CONC_AT_MU0= HOUFIN_AJ_MEMB_SAFE=1 HOUFIN_SETTLE_PERPIECE=1 HOUFIN_PATH_FINE=1 HOUFIN_OOR_HINGE=1 HOUFIN_BBL_SAFELOG=1 HOUFIN_BAND_SETTLE=1 HOUFIN_ADULT_RES=1 HOUFIN_DEP_CAP=1 HOUFIN_DEP_LOGIT=1 HOUFIN_POP_LEAVE_PRIOR=1 HOUFIN_NATK=1 HOUFIN_REC_PRIOR=1 HOUFIN_AJ_MEMB_EXACT=1 HOUFIN_NEST_NOALLEE=1 HOUFIN_NO_BLATE=1 HOUFIN_LEAVE_REAL=1 HOUFIN_PSI_ANNUAL=1 HOUFIN_ADULT_RES_RHOINIT=0.2 HOUFIN_LEAVE_REF=/work/07980/bwa386/ls6/houfin/research/takeover_claude/inits/leave_ref_KA_F.npz HOUFIN_LEAVE_RATIO=1 HOUFIN_DISP_ORDER=1 HOUFIN_LEAVE_RATIO_SD=0.5 HOUFIN_DISP_ORDER_SD=0.5
# (HOUFIN env: the export CODE line above, verbatim from the fit task)
export HMC_TAIL_PRIOR=15:0:1,18:0:1,17:-5:3 SMC_FIX_TAIL='cbc_counts[3],natal.gamma_raw,natal.g_adult'
INIT=${VI_FP_INIT:-/scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_KA_FP_F_gpu/seg1/best_params.npz}
DATA="--range_absence $B/inits/oor1124/range_absence_oor150.npz --specimens $B/inits/oor1124/specimens_oor150.npz --specimen_counts --native_viable $B/inits/native_viable_cells_eco.npz --native_viable_scale .05 --cbc_counts $B/inits/oor1124/cbc_early_oor150.npz --cbc_count_mode latent --cbc_source bbl --cbc_bbl_pairs $B/inits/bbl_summer_winter_pairs_nozero.csv --cbc_drift lin --bbl $B/inits/bbl_adult_marray.npz --bbl_until 2024 --bbl_disease --cbc_include_holdout --drop_pseudozeros"
EXTRA="--natal_gamma_fixed 0 --oor $B/inits/oor1124/oor150_cells.npz --oor_weight 1.0 --oor_power 4 --fix_sigma --sigma0 1.0 --natal $B/inits/nucal/natal_records_mayjul_enc_noapr_nativeadult.npz --natal_form cell --natal_t_offset 1"
if [ $M = prep ]; then
  PROG=$H/vi_prep_mass.py; unset SMC_CAL SMC_TEST_IDENTITY_HESS SMC_FLOOR
  export SMC_REF_MODE=1 SMC_REF_MAXITER=${SMC_REF_MAXITER:-3000} SMC_DIR=$OUT VI_PREP_COPY=${VI_FP_MASSOUT:-$VR/ref/FP_mass.npz}
else
  PROG=$H/vi_fit.py
  export VI_METHOD=$M VI_DIR=$OUT VI_MASS=${VI_MASS:-$VR/ref/FP_mass.npz}; unset VI_SMC_FINAL
  [ -f $VI_MASS ] || { vlog "REFUSE: no $VI_MASS"; rm -rf $GL; touch $OUT/FAILED; exit 2; }
fi
vlog "start $M gpu $CUDA_VISIBLE_DEVICES job ${SLURM_JOB_ID:-x} env: $ENVS"
nvidia-smi -i $CUDA_VISIBLE_DEVICES --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,noheader -l 60 > $OUT/gpumem_$(date +%s).csv 2>/dev/null & MP=$!
( while :; do touch $OUT/heartbeat; sleep 60; done ) & HB=$!
$Q/gpu_run.sh $PROG $DATA $EXTRA --hmc --init $INIT --out $OUT/launch_$(date +%s) --seed $SEED --hmc_hours 1000 >> $OUT/run.log 2>&1 &
PY=$!
trap 'kill -TERM $PY 2>/dev/null; wait $PY; kill $MP $HB 2>/dev/null; [ -f $RES ] || requeue "terminated"; rm -rf $GL; exit 143' TERM
wait $PY; rc=$?
kill $MP $HB 2>/dev/null; rm -rf $GL
vlog "end rc $rc result $( [ -f $RES ] && echo yes || echo NO)"
if [ ! -f $RES ]; then
  if [ $rc -gt 128 ] && [ $rc -lt 160 ]; then requeue "python killed by signal $((rc-128))"; else touch $OUT/FAILED; fi
fi
exit $rc
