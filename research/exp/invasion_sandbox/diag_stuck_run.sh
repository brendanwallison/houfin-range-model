#!/bin/bash
# diag_stuck_run.sh PLATFORM(cuda|cpu) OUTDIR : run diag_stuck_w3.py on W3_R2's saved states with exactly the final SMC's target settings
B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; Q=$B/runs/cpuq; H=$B/hmc; R=$B/runs/final
PLAT=${1:-cuda}; OUT=${2:-$R/DIAG_STUCK_W3}; mkdir -p $OUT
read OV INIT < $R/SMC_W3_R2/args.txt
sed "s/JAX_PLATFORMS=cuda/JAX_PLATFORMS=$PLAT/; s/MEM_FRACTION:-.45/MEM_FRACTION:-.90/" $Q/gpu_run.sh > $OUT/run_$PLAT.sh
export AGE_MODEL_CONFIG=$OV CODE=$B/code_scr1128 HOUFIN_SMOOTH_KINKS=1 HOUFIN_CONC_AT_MU0= HOUFIN_AJ_MEMB_SAFE=1
export HMC_TAIL_PRIOR=15:0:1,18:0:1,17:-5:3 SMC_FIX_TAIL=cbc_counts[3],natal.gamma_raw,natal.g_adult SMC_PRECOND_GROUPS=w_scale_raw SMC_PRECOND_SCALE=0.5
export SMC_LF=40 SMC_REF_MODE=1 DIAG_OUT=$OUT DIAG_SRC=$R/SMC_W3_R2 DIAG_HOURS=${DIAG_HOURS:-1.6} DIAG_NTRY=${DIAG_NTRY:-6}
unset SMC_WORKER_RANK SMC_REMOTE_WORKERS
DATA="--range_absence $B/inits/oor1124/range_absence_oor150.npz --specimens $B/inits/oor1124/specimens_oor150.npz --specimen_counts --native_viable $B/inits/native_viable_cells_eco.npz --native_viable_scale .05 --cbc_counts $B/inits/oor1124/cbc_early_oor150.npz --cbc_count_mode latent --cbc_source bbl --cbc_bbl_pairs $B/inits/bbl_summer_winter_pairs_nozero.csv --cbc_drift lin --bbl $B/inits/bbl_adult_marray.npz --bbl_until 2024 --bbl_disease --cbc_include_holdout --drop_pseudozeros --oor $B/inits/oor1124/oor150_cells.npz --oor_weight 1.0 --oor_power 4"
NAT="--natal_gamma_fixed 0 --natal $B/inits/nucal/natal_records_mayjul_enc_noapr_nativeadult.npz --natal_form cell --natal_t_offset 1"
echo "$(date '+%m-%d %T') diag start on $(hostname -s) platform $PLAT init $INIT" >> $OUT/diag_run.log
bash $OUT/run_$PLAT.sh $H/diag_stuck_w3.py --hmc --fix_sigma --sigma0 1.0 $DATA $NAT --init $INIT --out $OUT/launch_$(date +%s) --seed 9301 --hmc_hours 2 >> $OUT/diag_run.log 2>&1
echo "$(date '+%m-%d %T') diag end rc $?" >> $OUT/diag_run.log
