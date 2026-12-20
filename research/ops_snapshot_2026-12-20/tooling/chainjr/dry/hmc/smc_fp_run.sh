#!/bin/bash
# smc_fp_run.sh OUTNAME SEED (12-12): = smc_fin_run3.sh for the FINAL model with the PERSISTENCE FIELD (user 12-12): task 04_SCR_KA_FP_F (OV KA_mv_FP), apc_fp.npz, FP_smcref_flowmean.npz, FP_flowmean_init.npz. Header below is run3s.
# smc_fin_run.sh OUTNAME SEED (12-11): ONE island of the final-model posterior on ONE 3-GPU node (user 12-10: 3-GPU nodes only,
# no juggling). Run INSIDE a gpu-a100 job via srun --overlap; uses every GPU of the node (rank 0 + local workers), no remote
# workers, no gpuq requeue (legs resumed by hand from smc_state.npz). Settings = CAND2 production (hmc/c2one_run2.sh) except:
# code_cand7 + locked final model overlay / env / data (04_SCR_KA_FP_F_gpu.task); reference = Gaussian with the flow
# draws' covariance centred at the flow mean (inits/smcfin/FIN_smcref_flowmean.npz, SMC_REF_MODE off, SMC_FLOOR 1e-6);
# init = flow-mean params (FIN_flowmean_init.npz); natal constants loaded from the locked optimum (HOUFIN_NATAL_APC_LOAD);
# SMC_KFINAL 16 (CAND2: 8). Time-aware: stops >= 1.2 h before the job ends, at a stage boundary.
B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; F=$B/runs/final; H=$B/hmc; Q=$B/runs/cpuq; I=$B/inits/smcfin
NAME=${1:?}; SEED=${2:?}; OUT=$F/$NAME; mkdir -p $OUT; J=${SLURM_JOB_ID:?}; me=$(hostname -s); LOG=$OUT/legs.log
[ -f $OUT/smc_final.npz ] && { echo "done already" >> $LOG; exit 0; }
L=$(squeue -h -j $J -o %L | awk -F'[-:]' '{ if (NF==4) print ($1*86400+$2*3600+$3*60+$4); else if (NF==3) print ($1*3600+$2*60+$3); else print ($1*60+$2) }')
MARGIN=${SMC_LEG_MARGIN_H:-$( [ "$(nvidia-smi -L | grep -c GPU)" -ge 3 ] && echo 3.0 || echo 6.0 )}   # 12-11: pws10 checks the budget only BEFORE a stage; margin must exceed one stage (~2 h on 3 GPUs, ~5 h on 1)
HRS=$(python3 -c "print(round(max(0.0, ${L:-0}/3600. - $MARGIN), 2))")
NG=$(nvidia-smi -L | grep -c GPU)
[ "$NG" -ge 1 ] && [ "$NG" -le 3 ] || { echo "$(date '+%m-%d %T') REFUSE: $NG GPUs on $me" >> $LOG; exit 2; }   # 12-11: 1-3 local GPUs (one node; results do not depend on the worker count)
for i in $(seq 0 $((NG-1))); do u=$(nvidia-smi -i $i --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '); [ "${u:-99999}" -gt 1500 ] && { echo "$(date '+%m-%d %T') REFUSE: GPU $i busy ($u MiB)" >> $LOG; exit 2; }; done
export CUDA_VISIBLE_DEVICES=0; if [ "$NG" -gt 1 ]; then export SMC_WORKER_GPUS=$(seq -s, 1 $((NG-1))); else unset SMC_WORKER_GPUS; fi; unset SMC_REMOTE_WORKERS SMC_W SMC_STOP_AFTER_STAGE SMC_CHECK_RESUME SMC_POCKETS SMC_CAL SMC_TEST_IDENTITY_HESS SMC_REF_MAXITER
T=$Q/tasks_gpu/04_SCR_KA_FP_F_gpu.task
eval "$(grep '^export CODE=' $T | sed 's|takeover_claude/code_cand5|takeover_claude/code_cand7|')"
export XLA_PYTHON_CLIENT_MEM_FRACTION=.90 AGE_MODEL_CONFIG=$(grep '^OV=' $T | cut -d'"' -f2) HOUFIN_NATAL_APC_LOAD=$I/apc_fp.npz
eval "DATA=$(grep '^DATA=' $T | cut -d= -f2-)"; eval "EXTRA=$(grep '^EXTRA=' $T | cut -d= -f2-)"
export HMC_TAIL_PRIOR=15:0:1,18:0:1,17:-5:3 SMC_FIX_TAIL='cbc_counts[3],natal.gamma_raw,natal.g_adult'
export SMC_DIR=$OUT SMC_REF_MODE=0 SMC_FLOOR=1e-6 SMC_N=128 SMC_K=2 SMC_KFINAL=16 SMC_ESS=.8 SMC_MOVE=hmc SMC_H0=.005 SMC_LF=40 \
       SMC_DR=1 SMC_DR_K=5 SMC_DR_LMAX=80 SMC_JMIN=1 SMC_REWHITEN=1 SMC_COV_DEDUP=1 SMC_PRECOND_GROUPS=w_scale_raw SMC_PRECOND_SCALE=0.5 \
       SMC_WORKER_START_TIMEOUT=2400 SMC_WORKER_TIMEOUT=3600 SMC_WORKER_TOL=1e-3
[ -f $OUT/smc_mass.npz ] || cp $I/FP_smcref_flowmean.npz $OUT/smc_mass.npz
echo "$(date '+%m-%d %T') start job $J host $me gpus $NG hours $HRS code $CODE" >> $LOG
env | grep -E '^(HOUFIN_|SMC_|CODE=|AGE_MODEL_CONFIG=)' | sort > $OUT/env_$(date +%s).txt
nvidia-smi --query-gpu=timestamp,index,memory.used,utilization.gpu --format=csv,noheader -l 60 > $OUT/gpumem_$(date +%s).csv 2>/dev/null & MP=$!
$Q/gpu_run.sh $H/laplace_fit_smc_pws10.py $DATA $EXTRA --hmc --init $I/FP_flowmean_init.npz --out $OUT/launch_$(date +%s) --seed $SEED --hmc_hours $HRS >> $OUT/run.log 2>&1; rc=$?
kill $MP 2>/dev/null
echo "$(date '+%m-%d %T') exit rc $rc stages $(grep -c '"stage": "smc_stage"' $OUT/smc_trace.jsonl 2>/dev/null) final $( [ -f $OUT/smc_final.npz ] && echo yes || echo no)" >> $LOG
