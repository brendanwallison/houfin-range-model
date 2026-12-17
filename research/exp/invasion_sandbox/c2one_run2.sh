#!/bin/bash
# c2one_run2.sh (12-08: = c2one_run.sh with pws10 worker-loss redistribution): ONE full CAND2 posterior on every GPU we hold (user 12-07: "focus on getting one full posterior as soon as
# you can. There is always time for replicates later"). Continues runs/final/SMC_CAND2_r1 (seed 7101, settings of smc_cand2_prod.sh)
# from its smc_state.npz. Coordinator (rank 0) + one local worker per other free GPU on the coordinator node (runs/final/c2_cnode) +
# remote workers listed in runs/final/c2_remote ("host:gpu,..."; their GPUs are held by holder_c2.sh). pws9 worker fallback: a lost
# or late worker is dropped and rank 0 recomputes its particles with the same per-particle keys, so results do not depend on the
# worker count. Time-aware (stops before the slot ends), requeues itself (front of queue) until smc_final.npz exists.
# Task file: gpuq/pending/a_00000_01_c2one.sh = "bash $H/c2one_run.sh". On any other host it puts itself back and exits.
B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; G=$B/runs/gpuq; F=$B/runs/final; H=$B/hmc; Q=$B/runs/cpuq
OUT=$F/SMC_CAND2_r1; me=$(hostname -s); J=${SLURM_JOB_ID:-x}; TN=a_00000_01_c2one2.sh; LOG=$F/c2one.log
log() { echo "$(date '+%m-%d %T') $me job $J: $*" >> $LOG; }
requeue() { printf '#!/bin/bash\nbash %s/c2one_run2.sh\n' $H > $G/pending/$TN; log "requeued ($1)"; }
[ -f $OUT/smc_final.npz ] && { log "smc_final.npz exists; done"; exit 0; }
CN=$(cat $F/c2_cnode 2>/dev/null)
[ "$me" = "$CN" ] || { sleep 60; requeue "not the coordinator node ($CN)"; exit 0; }
if [ -f $OUT/run.lock ]; then
  read oj oh < $OUT/run.lock
  if [ "$oj" != "$J" ] && squeue -h -j $oj -o %T 2>/dev/null | grep -q RUNNING && \
     ssh -o BatchMode=yes -o ConnectTimeout=20 $oh "pgrep -u $USER -f laplace_fit_smc_pws >/dev/null" 2>/dev/null && \
     ssh -o BatchMode=yes $oh "for p in \$(pgrep -u $USER -f laplace_fit_smc_pws); do grep -qz '^SMC_DIR=$OUT\$' /proc/\$p/environ && exit 0; done; exit 1" 2>/dev/null; then
    log "already running in job $oj on $oh; nothing to do"; exit 0
  fi
fi
# time left in this job -> run hours (stop >= 1.2 h before the end, at a stage boundary)
L=$(squeue -h -j $J -o %L 2>/dev/null | awk -F'[-:]' '{ if (NF==4) print ($1*86400+$2*3600+$3*60+$4); else if (NF==3) print ($1*3600+$2*60+$3); else print ($1*60+$2) }')
HRS=$(python3 -c "print(round(max(0.0, ${L:-0}/3600. - 1.2), 2))")
python3 -c "import sys; sys.exit(0 if float('$HRS') < 2.5 else 1)" && { sleep 60; requeue "only ${L:-0} s left"; exit 0; }
# claim every GPU on this node; wait up to 20 min for GPUs still being released by stopped runs
NG=$(nvidia-smi -L 2>/dev/null | grep -c GPU); NG=${NG:-1}; GLS=(); IDS=()
for w in $(seq 1 20); do
  for i in $(seq 0 $((NG-1))); do
    [[ " ${IDS[*]} " == *" $i "* ]] && continue
    used=$(nvidia-smi -i $i --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
    [ "${used:-99999}" -gt 1500 ] && continue
    mkdir $G/mvlock_${me}_$i 2>/dev/null && { GLS+=($G/mvlock_${me}_$i); IDS+=($i); echo "c2one $J" > $G/mvlock_${me}_$i/who; }
  done
  [ ${#IDS[@]} -ge $NG ] && break
  sleep 60
done
release() { for l in "${GLS[@]}"; do rm -rf "$l"; done; }
[ ${#IDS[@]} -eq 0 ] && { sleep 60; requeue "no free GPU on $me"; exit 0; }
LOCAL=("${IDS[@]}")
export CUDA_VISIBLE_DEVICES=${LOCAL[0]}
if [ ${#LOCAL[@]} -gt 1 ]; then export SMC_WORKER_GPUS=$(IFS=,; echo "${LOCAL[*]:1}"); else unset SMC_WORKER_GPUS; fi
RW=$(cat $F/c2_remote 2>/dev/null); [ -n "$RW" ] && export SMC_REMOTE_WORKERS=$RW || unset SMC_REMOTE_WORKERS
unset SMC_W SMC_STOP_AFTER_STAGE SMC_CHECK_RESUME SMC_POCKETS SMC_CAL SMC_TEST_IDENTITY_HESS
echo "$J $me" > $OUT/run.lock
C=$B/code_refit1202scrresddlg_cand2
export AGE_MODEL_CONFIG=$B/refit1202/finch/scr/ov/OV_SCR_ddLw_c22_litad100.json XLA_PYTHON_CLIENT_MEM_FRACTION=.90 CODE=$C
export HOUFIN_SMOOTH_KINKS=1 HOUFIN_CONC_AT_MU0= HOUFIN_AJ_MEMB_SAFE=1 HOUFIN_SETTLE_PERPIECE=1 HOUFIN_PATH_FINE=1 HOUFIN_OOR_HINGE=1 \
       HOUFIN_BBL_SAFELOG=1 HOUFIN_BAND_SETTLE=1 HOUFIN_ADULT_RES=1 HOUFIN_DEP_CAP=1 HOUFIN_DEP_LOGIT=1 HOUFIN_POP_LEAVE_PRIOR=1 HOUFIN_NATK=1 HOUFIN_REC_PRIOR=1 HOUFIN_AJ_MEMB_EXACT=1
export HMC_TAIL_PRIOR=15:0:1,18:0:1,17:-5:3 SMC_FIX_TAIL='cbc_counts[3],natal.gamma_raw,natal.g_adult'
export SMC_DIR=$OUT SMC_REF_MODE=1 SMC_REF_MAXITER=3000 SMC_N=128 SMC_K=2 SMC_KFINAL=8 SMC_ESS=.8 SMC_MOVE=hmc SMC_H0=.005 SMC_LF=40 \
       SMC_DR=1 SMC_DR_K=5 SMC_DR_LMAX=80 SMC_JMIN=1 SMC_REWHITEN=1 SMC_COV_DEDUP=1 SMC_PRECOND_GROUPS=w_scale_raw SMC_PRECOND_SCALE=0.5 \
       SMC_WORKER_START_TIMEOUT=2400 SMC_WORKER_TIMEOUT=3600 SMC_WORKER_TOL=1e-3
INIT=/scratch/07980/bwa386/houfin_cpuq/SCR/04_SCR_CAND2_F_gpu/seg1/best_params.npz
[ -f $OUT/smc_mass.npz ] || cp /scratch/07980/bwa386/houfin_vi/ref/CAND2_mass.npz $OUT/smc_mass.npz
DATA="--range_absence $B/inits/oor1124/range_absence_oor150.npz --specimens $B/inits/oor1124/specimens_oor150.npz --specimen_counts --native_viable $B/inits/native_viable_cells_eco.npz --native_viable_scale .05 --cbc_counts $B/inits/oor1124/cbc_early_oor150.npz --cbc_count_mode latent --cbc_source bbl --cbc_bbl_pairs $B/inits/bbl_summer_winter_pairs_nozero.csv --cbc_drift lin --bbl $B/inits/bbl_adult_marray.npz --bbl_until 2024 --bbl_disease --cbc_include_holdout --drop_pseudozeros"
EXTRA="--natal_gamma_fixed 0 --oor $B/inits/oor1124/oor150_cells.npz --oor_weight 1.0 --oor_power 4 --fix_sigma --sigma0 1.0 --natal $B/inits/nucal/natal_records_mayjul_enc_noapr_nativeadult.npz --natal_form cell --natal_t_offset 1"
mine() { for p in $(pgrep -u $(id -u) -f "laplace_fit_smc_pws(9|10).py"); do grep -qz "^SMC_DIR=$OUT\$" /proc/$p/environ 2>/dev/null && echo $p; done; }
trap 'kill -TERM $(mine) $(jobs -p) 2>/dev/null; sleep 15; kill -KILL $(mine) 2>/dev/null; [ -f $OUT/smc_final.npz ] || requeue "TERM (slot end)"; rm -f $OUT/run.lock; release; exit 143' TERM
trap 'release' EXIT
nvidia-smi --query-gpu=timestamp,index,memory.used,utilization.gpu --format=csv,noheader -l 60 > $OUT/gpumem_c2one_$(date +%s).csv 2>/dev/null & MP=$!
log "start: local GPUs ${IDS[*]} (coordinator ${LOCAL[0]}, workers ${SMC_WORKER_GPUS:-none}), remote ${SMC_REMOTE_WORKERS:-none}, hours $HRS"
echo "start $(date +%s) host $me gpus ${IDS[*]} remote ${SMC_REMOTE_WORKERS:-none} job $J (c2one)" >> $OUT/legs.log
$Q/gpu_run.sh $H/laplace_fit_smc_pws10.py $DATA $EXTRA --hmc --init $INIT --out $OUT/launch_$(date +%s) --seed 7101 --hmc_hours $HRS >> $OUT/run.log 2>&1 & wait $!; rc=$?
kill $MP 2>/dev/null; rm -f $OUT/run.lock
log "sampler exit rc $rc; stages $(grep -c '"stage": "smc_stage"' $OUT/smc_trace.jsonl)"
if [ -f $OUT/smc_final.npz ]; then log "DONE"; echo DONE > $OUT/PROD_DONE
elif [ $rc -eq 0 ]; then requeue "time limit"
else { echo "rc $rc"; tail -8 $OUT/run.log | cut -c1-500; } > $OUT/PROD_FAILED; log "FAILED rc $rc (see PROD_FAILED)"; fi
