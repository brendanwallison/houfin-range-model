#!/bin/bash
# usage: TAG=.. RF_STAGES=.. [HOUFIN_* switches] RF_CORES=26-31 RF_THREADS=6 bash runrf.sh   (LOCAL CPU only)
SP=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad; R=$SP/smc/scr
W=/mnt/c/Dev/houfin-range-model/.worktrees/route-variance; B=/work/07980/bwa386/ls6/houfin/research/takeover_claude
O=/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR; mkdir -p $O
DATA="--range_absence $B/inits/oor1124/range_absence_oor150.npz --specimens $B/inits/oor1124/specimens_oor150.npz --specimen_counts --native_viable $B/inits/native_viable_cells_eco.npz --native_viable_scale .05 --cbc_counts $B/inits/oor1124/cbc_early_oor150.npz --cbc_count_mode latent --cbc_source bbl --cbc_bbl_pairs $B/inits/bbl_summer_winter_pairs_nozero.csv --cbc_drift lin --bbl ${RF_BBL:-$B/inits/bbl_adult_marray.npz} --bbl_until 2024 --bbl_disease --cbc_include_holdout --drop_pseudozeros --oor $B/inits/oor1124/oor150_cells.npz --oor_weight 1.0 --oor_power 4"
NAT="--natal_gamma_fixed 0 --natal $B/inits/nucal/natal_records_mayjul_enc_noapr_nativeadult.npz --natal_form cell --natal_t_offset 1"
export TAKEOVER_CODE_ROOT=${RF_CODE:-$SP/code_refit1202} AGE_MODEL_CONFIG=${RF_OV:-$R/OV_SCR1125_IFDKW1_LEFF_local.json} HOUFIN_AJ_MEMB_SAFE=1 HOUFIN_SMOOTH_KINKS=1 HOUFIN_CONC_AT_MU0= SBX_DEVICE=cpu SBX_THREADS=${RF_THREADS:-6} SBX_CORES=${RF_CORES:-26-31} JAX_PLATFORMS=cpu RF_OUT=$O
exec bash $SP/fixattr/local_takeover_run_mt.sh $SP/fixattr/rf_jvp_ps.py --hmc --fix_sigma --sigma0 ${RF_SIGMA:-1.0} $DATA $NAT --init ${RF_INIT:-$O/../SCR1125/P_RO1_LEFF.npz} --out $O/run_$TAG --seed 1
