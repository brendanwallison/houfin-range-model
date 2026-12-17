#!/bin/bash
# smc_pnk_pilot2.sh (12-06): SMC-HMC PILOT on the leading candidate PNKL100 as it stands (no recovery prior, guarded adult-journey
# membership), launched to fill an idle slot while the user decides the final target. = smc_pnk_smoke.sh (passed 12-06: resume
# check 2.2e-7, peak 38.0 GB, 2.26 s/gradient) with N 32, seed 5150, stop after 6 stages, and a requeue when the slot ends
# (resumes from smc_state.npz). Purpose: stage dynamics as particles spread -- step size, acceptance, rewhitening condition number
# and the directions behind it, energy walls, ancestral lines, native-kernel / leaving-rate ridge. Not a production posterior.
# Done marker: $OUT/PILOT_DONE.
B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; G=$B/runs/gpuq; Q=$B/runs/cpuq; H=$B/hmc
OUT=$B/runs/final/SMC_PNK_pilot2; mkdir -p $OUT; me=$(hostname -s)
[ -f $OUT/PILOT_DONE ] && exit 0
NG=$(nvidia-smi -L 2>/dev/null | grep -c GPU); GL=
for i in $(seq 0 $((${NG:-1}-1))); do
  used=$(nvidia-smi -i $i --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | tr -d ' ')
  [ "${used:-99999}" -gt 1500 ] && continue
  if mkdir $G/mvlock_${me}_$i 2>/dev/null; then GL=$G/mvlock_${me}_$i; export CUDA_VISIBLE_DEVICES=$i; break; fi
done
[ -z "$GL" ] && { sleep 60; cp $H/smc_pnk_pilot2.sh $G/pending/a_00002_smc_pnk_pilot2.sh; exit 0; }
echo "smc_pnk_pilot2 ${SLURM_JOB_ID:-x} $(date +%s)" > $GL/who
trap 'rm -rf $GL' EXIT
C=$B/code_refit1202scrresddlg_popnatk
export AGE_MODEL_CONFIG=$B/refit1202/finch/scr/ov/OV_SCR_ddLw_c22_litad100.json XLA_PYTHON_CLIENT_MEM_FRACTION=.90 CODE=$C
export HOUFIN_SMOOTH_KINKS=1 HOUFIN_CONC_AT_MU0= HOUFIN_AJ_MEMB_SAFE=1 HOUFIN_SETTLE_PERPIECE=1 HOUFIN_PATH_FINE=1 HOUFIN_OOR_HINGE=1 \
       HOUFIN_BBL_SAFELOG=1 HOUFIN_BAND_SETTLE=1 HOUFIN_ADULT_RES=1 HOUFIN_DEP_CAP=1 HOUFIN_DEP_LOGIT=1 HOUFIN_POP_LEAVE_PRIOR=1 HOUFIN_NATK=1
export HMC_TAIL_PRIOR=15:0:1,18:0:1,17:-5:3 SMC_FIX_TAIL='cbc_counts[3],natal.gamma_raw,natal.g_adult'
export SMC_DIR=$OUT SMC_REF_MODE=1 SMC_REF_MAXITER=3000 SMC_N=${SMC_N_PILOT:-32} SMC_K=2 SMC_KFINAL=8 SMC_ESS=.8 SMC_MOVE=hmc SMC_H0=.005 SMC_LF=40 \
       SMC_DR=1 SMC_DR_K=5 SMC_DR_LMAX=80 SMC_JMIN=1 SMC_REWHITEN=1 SMC_COV_DEDUP=1 SMC_PRECOND_GROUPS=w_scale_raw SMC_PRECOND_SCALE=0.5 SMC_W=1
unset SMC_WORKER_GPUS SMC_POCKETS SMC_CAL SMC_TEST_IDENTITY_HESS
INIT=/scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_PNKL100_F_gpu/seg1/best_params.npz
[ -f $OUT/smc_mass.npz ] || cp /scratch/07980/bwa386/houfin_vi/runs/pnk_prep_s1/smc_mass.npz $OUT/smc_mass.npz
DATA="--range_absence $B/inits/oor1124/range_absence_oor150.npz --specimens $B/inits/oor1124/specimens_oor150.npz --specimen_counts --native_viable $B/inits/native_viable_cells_eco.npz --native_viable_scale .05 --cbc_counts $B/inits/oor1124/cbc_early_oor150.npz --cbc_count_mode latent --cbc_source bbl --cbc_bbl_pairs $B/inits/bbl_summer_winter_pairs_nozero.csv --cbc_drift lin --bbl $B/inits/bbl_adult_marray.npz --bbl_until 2024 --bbl_disease --cbc_include_holdout --drop_pseudozeros"
EXTRA="--natal_gamma_fixed 0 --oor $B/inits/oor1124/oor150_cells.npz --oor_weight 1.0 --oor_power 4 --fix_sigma --sigma0 1.0 --natal $B/inits/nucal/natal_records_mayjul_enc_noapr_nativeadult.npz --natal_form cell --natal_t_offset 1"
nvidia-smi -i $CUDA_VISIBLE_DEVICES --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,noheader -l 30 > $OUT/gpumem_$(date +%s).csv 2>/dev/null & MP=$!
run() { $Q/gpu_run.sh $H/laplace_fit_smc_pws9.py $DATA $EXTRA --hmc --init $INIT --out $OUT/launch_$(date +%s) --seed 6262 --hmc_hours 20 >> $OUT/run.log 2>&1; }
trap 'kill -TERM $(jobs -p) 2>/dev/null; wait; printf "#!/bin/bash
bash $H/smc_pnk_pilot2.sh
" > $G/pending/a_00002_smc_pnk_pilot2.sh; rm -rf $GL; exit 143' TERM
t0=$(date +%s); SMC_STOP_AFTER_STAGE=${SMC_PILOT_STAGES:-6} run & wait $!; rc1=$?; t1=$(date +%s)
kill $MP 2>/dev/null
peak=$(awk -F, '{gsub(/ MiB/,"",$2); if ($2+0>m) m=$2+0} END {print m}' $OUT/gpumem_*.csv)
nst=$(grep -c '"stage": "smc_stage"' $OUT/smc_trace.jsonl 2>/dev/null)
if [ $rc1 -eq 0 ] && grep -q '"smc_stop"' $OUT/smc_trace.jsonl; then
  { echo "host $me job ${SLURM_JOB_ID:-x} rc $rc1 sec $((t1-t0)) stages $nst peak MiB $peak"; tail -2 $OUT/smc_trace.jsonl | cut -c1-600; } > $OUT/PILOT_DONE
else
  { echo "rc $rc1 after $((t1-t0)) s, stages $nst"; tail -5 $OUT/run.log | cut -c1-400; } > $OUT/PILOT_FAILED
fi
