#!/bin/bash
# arm4fn.sh OUTNAME SCRIPT CORES THREADS (12-29): end-to-end CPU test of the sampler on the simplified four-field model (4FN), W=3 local CPU ranks,
# tiny settings (N=6, LF 2, DR 2/4), stop after stage 1. Env = TACC task 04_SCR_KAJR_4FNA_F_gpu + smc_4fn_run.sh, local code tree / overlay.
SP=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad; T=$SP/pull/e2e
B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; V=/mnt/e/Datasets/houfin/grid54/sandbox/VI_4FN
export HOUFIN_SMOOTH_KINKS=1 HOUFIN_CONC_AT_MU0= HOUFIN_AJ_MEMB_SAFE=1 HOUFIN_SETTLE_PERPIECE=1 HOUFIN_PATH_FINE=1 HOUFIN_OOR_HINGE=1 HOUFIN_BBL_SAFELOG=1 HOUFIN_BAND_SETTLE=1 HOUFIN_ADULT_RES=1 HOUFIN_DEP_CAP=1 HOUFIN_DEP_LOGIT=1 HOUFIN_POP_LEAVE_PRIOR=1 HOUFIN_NATK=1 HOUFIN_REC_PRIOR=1 HOUFIN_AJ_MEMB_EXACT=1 HOUFIN_NEST_NOALLEE=1 HOUFIN_NO_BLATE=1 HOUFIN_LEAVE_REAL=1 HOUFIN_PSI_ANNUAL=1 HOUFIN_ADULT_RES_RHOINIT=0.2 HOUFIN_LEAVE_REF=/mnt/e/Datasets/houfin/grid54/sandbox/SCREEN/leave_ref_KA_F.npz HOUFIN_LEAVE_RATIO=1 HOUFIN_DISP_ORDER=1 HOUFIN_LEAVE_RATIO_SD=0.5 HOUFIN_DISP_ORDER_SD=0.5 HOUFIN_JUV_WHOLE_RENORM=1 HOUFIN_DISEASE_COHERENT=1 HOUFIN_BBL_RESYEAR=1 HOUFIN_SPINUP_RES_CARRY=1 HOUFIN_BBL_K0=1 HOUFIN_FLOOR_N50=10 HOUFIN_NATK_SHAPE=1 HOUFIN_NATK_SHAPE_SD=0.1 HOUFIN_NO_DEPCAP=1 HOUFIN_NO_AGEPRIOR=1 HOUFIN_DROP_DEAD=1 HOUFIN_DIS_NATW=1 HOUFIN_NO_WSEV=1 HOUFIN_ALLOW_CPU=1
export HOUFIN_NATAL_APC_LOAD=$V/apc_4fn.npz
unset HMC_TAIL_PRIOR SMC_FIX_TAIL SMC_WORKER_GPUS SMC_REMOTE_WORKERS SMC_CHECK_RESUME SMC_POCKETS SMC_CAL
export TAKEOVER_CODE_ROOT=$SP/code_cand7jr5_finherr AGE_MODEL_CONFIG=$SP/fixattr/OV_KA_mv_FP_newprior_finspl0k02_local.json SBX_DEVICE=cpu SBX_THREADS=$4 SBX_CORES=$3 RF_MT=0
O=$T/out/$1; mkdir -p $O
export SMC_DIR=$O SMC_W=3 SMC_REF_MODE=0 SMC_FLOOR=1e-6 SMC_N=6 SMC_K=2 SMC_KFINAL=16 SMC_ESS=.8 SMC_MOVE=hmc SMC_H0=.005 SMC_LF=2 \
       SMC_DR=1 SMC_DR_K=2 SMC_DR_LMAX=4 SMC_JMIN=1 SMC_REWHITEN=1 SMC_COV_DEDUP=1 SMC_PRECOND_GROUPS=w_scale_raw SMC_PRECOND_SCALE=0.5 \
       SMC_WORKER_START_TIMEOUT=2400 SMC_WORKER_TIMEOUT=3600 SMC_WORKER_TOL=1e-3 SMC_STOP_AFTER_STAGE=${STOPST:-1}
[ -f $O/smc_mass.npz ] || cp $V/4FN_smcref_flowmean.npz $O/smc_mass.npz
DATA="--range_absence $B/inits/oor1124/range_absence_oor150.npz --specimens $B/inits/oor1124/specimens_oor150.npz --specimen_counts --native_viable $B/inits/native_viable_cells_eco.npz --native_viable_scale .05 --cbc_counts $B/inits/oor1124/cbc_early_oor150.npz --cbc_count_mode latent --cbc_source bbl --cbc_bbl_pairs $B/inits/bbl_summer_winter_pairs_nozero.csv --cbc_drift lin --bbl /mnt/e/Datasets/houfin/grid54/sandbox/RENORM_JUV/bbl_adult_marray_k0season.npz --bbl_until 2024 --bbl_disease --cbc_include_holdout --drop_pseudozeros"
EXTRA="--natal_gamma_fixed 0 --oor $B/inits/oor1124/oor150_cells.npz --oor_weight 1.0 --oor_power 4 --fix_sigma --sigma0 0.5 --natal $B/inits/nucal/natal_records_mayjul_enc_noapr_nativeadult.npz --natal_form cell --natal_t_offset 1"
echo "$(date '+%T') start $1 $2 pull=${SMC_PULL:-0}" >> $T/out/arms.log
bash $SP/fixattr/local_takeover_run_mt.sh $T/$2 $DATA $EXTRA --hmc --init $V/4FN_flowmean_init.npz --out $O/launch_$(date +%s) --seed 7201 --hmc_hours 100 >> $O/run.log 2>&1
echo "$(date '+%T') end $1 rc $?" >> $T/out/arms.log
