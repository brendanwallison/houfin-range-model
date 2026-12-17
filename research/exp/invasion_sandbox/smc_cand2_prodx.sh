#!/bin/bash
# smc_cand2_prod.sh REP SEED (12-07): PRODUCTION SMC-HMC on the final target CAND2 (PNKL100 + informed recovery prior + exact
# adult-journey membership; tree _cand2, init CAND2_F MAP, mass cand2_prep_s1). Methods settings: 128 particles, ESS .8,
# 2 sweeps x 40 leapfrog, delayed rejection, 8 final sweeps; two replicates (REP 1/2, distinct seeds). Same machinery as
# smc_cand2_smoke.sh / smc_pnk_pilot.sh (smoke-tested save+resume). Runs until the driver logs smc_done (smc_final.npz);
# on slot end (TERM) or --hmc_hours it requeues itself and resumes from smc_state.npz (last completed stage).
# TERM trap kills the python child found by SMC_DIR in its environment (the pilot trap only reached the parent shell; a
# command-line pattern missed it on 12-07).
# smc_cand2_prodx.sh (12-07) = smc_cand2_prod.sh for EXTRA runs on spare GPUs (replicate 3, 32-particle scout): own file so the
# running r1/r2 scripts are never edited under bash; PRIO default a_00004 (never ahead of r1/r2); NPART default 128.
# Markers: $OUT/PROD_DONE (smc_final.npz present) or $OUT/PROD_FAILED (nonzero rc without TERM; needs a look).
REP=${1:?}; SEED=${2:?}
B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; G=$B/runs/gpuq; Q=$B/runs/cpuq; H=$B/hmc
OUT=$B/runs/final/SMC_CAND2_r$REP; mkdir -p $OUT; me=$(hostname -s); PRIO=${PRIO:-a_00004}; NPART=${NPART:-128}; TN=${PRIO}_smc_cand2_prodx_r$REP.sh
[ -f $OUT/PROD_DONE ] || [ -f $OUT/PROD_FAILED ] && exit 0
requeue() { printf '#!/bin/bash\nPRIO=%s NPART=%s bash %s/smc_cand2_prodx.sh %s %s\n' $PRIO $NPART $H $REP $SEED > $G/pending/$TN; }
NG=$(nvidia-smi -L 2>/dev/null | grep -c GPU); GL=
for i in $(seq 0 $((${NG:-1}-1))); do
  used=$(nvidia-smi -i $i --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | tr -d ' ')
  [ "${used:-99999}" -gt 1500 ] && continue
  if mkdir $G/mvlock_${me}_$i 2>/dev/null; then GL=$G/mvlock_${me}_$i; export CUDA_VISIBLE_DEVICES=$i; break; fi
done
[ -z "$GL" ] && { sleep 60; requeue; exit 0; }
echo "smc_cand2_prod_r$REP ${SLURM_JOB_ID:-x} $(date +%s)" > $GL/who
trap 'rm -rf $GL' EXIT
C=$B/code_refit1202scrresddlg_cand2
export AGE_MODEL_CONFIG=$B/refit1202/finch/scr/ov/OV_SCR_ddLw_c22_litad100.json XLA_PYTHON_CLIENT_MEM_FRACTION=.90 CODE=$C
export HOUFIN_SMOOTH_KINKS=1 HOUFIN_CONC_AT_MU0= HOUFIN_AJ_MEMB_SAFE=1 HOUFIN_SETTLE_PERPIECE=1 HOUFIN_PATH_FINE=1 HOUFIN_OOR_HINGE=1 \
       HOUFIN_BBL_SAFELOG=1 HOUFIN_BAND_SETTLE=1 HOUFIN_ADULT_RES=1 HOUFIN_DEP_CAP=1 HOUFIN_DEP_LOGIT=1 HOUFIN_POP_LEAVE_PRIOR=1 HOUFIN_NATK=1 HOUFIN_REC_PRIOR=1 HOUFIN_AJ_MEMB_EXACT=1
export HMC_TAIL_PRIOR=15:0:1,18:0:1,17:-5:3 SMC_FIX_TAIL='cbc_counts[3],natal.gamma_raw,natal.g_adult'
export SMC_DIR=$OUT SMC_REF_MODE=1 SMC_REF_MAXITER=3000 SMC_N=$NPART SMC_K=2 SMC_KFINAL=8 SMC_ESS=.8 SMC_MOVE=hmc SMC_H0=.005 SMC_LF=40 \
       SMC_DR=1 SMC_DR_K=5 SMC_DR_LMAX=80 SMC_JMIN=1 SMC_REWHITEN=1 SMC_COV_DEDUP=1 SMC_PRECOND_GROUPS=w_scale_raw SMC_PRECOND_SCALE=0.5 SMC_W=1
unset SMC_WORKER_GPUS SMC_POCKETS SMC_CAL SMC_TEST_IDENTITY_HESS SMC_STOP_AFTER_STAGE SMC_CHECK_RESUME
INIT=/scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_CAND2_F_gpu/seg1/best_params.npz
[ -f $OUT/smc_mass.npz ] || cp /scratch/07980/bwa386/houfin_vi/ref/CAND2_mass.npz $OUT/smc_mass.npz
DATA="--range_absence $B/inits/oor1124/range_absence_oor150.npz --specimens $B/inits/oor1124/specimens_oor150.npz --specimen_counts --native_viable $B/inits/native_viable_cells_eco.npz --native_viable_scale .05 --cbc_counts $B/inits/oor1124/cbc_early_oor150.npz --cbc_count_mode latent --cbc_source bbl --cbc_bbl_pairs $B/inits/bbl_summer_winter_pairs_nozero.csv --cbc_drift lin --bbl $B/inits/bbl_adult_marray.npz --bbl_until 2024 --bbl_disease --cbc_include_holdout --drop_pseudozeros"
EXTRA="--natal_gamma_fixed 0 --oor $B/inits/oor1124/oor150_cells.npz --oor_weight 1.0 --oor_power 4 --fix_sigma --sigma0 1.0 --natal $B/inits/nucal/natal_records_mayjul_enc_noapr_nativeadult.npz --natal_form cell --natal_t_offset 1"
nvidia-smi -i $CUDA_VISIBLE_DEVICES --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,noheader -l 60 > $OUT/gpumem_$(date +%s).csv 2>/dev/null & MP=$!
mykids() { for p in $(pgrep -u $(id -u) -f laplace_fit_smc_pws9.py); do grep -qz "^SMC_DIR=$OUT\$" /proc/$p/environ 2>/dev/null && echo $p; done; }
trap 'kill -TERM $(mykids) $(jobs -p) 2>/dev/null; sleep 10; kill -KILL $(mykids) 2>/dev/null; requeue; echo "TERM $(date +%s) job ${SLURM_JOB_ID:-x}" >> $OUT/legs.log; rm -rf $GL; exit 143' TERM
echo "start $(date +%s) host $me gpu $CUDA_VISIBLE_DEVICES job ${SLURM_JOB_ID:-x}" >> $OUT/legs.log
t0=$(date +%s)
$Q/gpu_run.sh $H/laplace_fit_smc_pws9.py $DATA $EXTRA --hmc --init $INIT --out $OUT/launch_$(date +%s) --seed $SEED --hmc_hours 200 >> $OUT/run.log 2>&1 & wait $!; rc=$?
kill $MP 2>/dev/null; t1=$(date +%s)
nst=$(grep -c '"stage": "smc_stage"' $OUT/smc_trace.jsonl 2>/dev/null)
echo "end $t1 rc $rc sec $((t1-t0)) stages $nst" >> $OUT/legs.log
if [ -f $OUT/smc_final.npz ] && grep -q '"smc_done"' $OUT/smc_trace.jsonl; then
  { echo "host $me job ${SLURM_JOB_ID:-x} rc $rc stages $nst"; tail -3 $OUT/smc_trace.jsonl | cut -c1-800; } > $OUT/PROD_DONE
elif [ $rc -eq 0 ] && grep -q '"smc_time_limit"' $OUT/smc_trace.jsonl; then
  requeue
else
  { echo "rc $rc after $((t1-t0)) s, stages $nst"; tail -8 $OUT/run.log | cut -c1-500; } > $OUT/PROD_FAILED
fi
