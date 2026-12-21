#!/bin/bash
# local_direct_nlv.sh NAME OVNAME INIT_ON_TACC CORES (11-20 night): run a code_nleave fit locally (no TACC claim), same DATA0 as
# lane.sh + natal EXTRA, local overlay copy; results stay in LOCALRUN/NAME; resumes from LOCALRUN/NAME/run/best_params.npz if present.
t=$1; OVN=$2; INITT=$3; CORES=$4
SP=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad; C=$SP/cpuq; CD=$SP/code_nleave
S="ssh -S /home/breallis/.ssh/cm-tacc"; H=bwa386@ls6.tacc.utexas.edu; B=/work/07980/bwa386/ls6/houfin/research/takeover_claude
W=/mnt/c/Dev/houfin-range-model/.worktrees/route-variance; L=/mnt/e/Datasets/houfin/grid54/sandbox/LOCALRUN/$t; mkdir -p $L
cp $CD/ov/$OVN.json $L/ov.json || exit 1
[ -e $L/init.npz ] || rsync -a -e "$S" $H:$INITT $L/init.npz || exit 1
INIT=$L/init.npz; if [ -e $L/run/best_params.npz ]; then n=$(ls -d $L/run_prev* 2>/dev/null | wc -l); mv $L/run $L/run_prev$n; INIT=$L/run_prev$n/best_params.npz; fi
DATA0="--range_absence $B/inits/range_absence_final.npz --specimens $B/inits/specimens_cache_collectors.npz --specimen_counts --native_viable $B/inits/native_viable_cells_eco.npz --native_viable_scale .05 --cbc_counts /work/07980/bwa386/ls6/houfin/research/grid54/inputs/cbc_early_20261110_rel1000/cbc_early.npz --cbc_count_mode latent --cbc_source bbl --cbc_bbl_pairs $B/inits/bbl_summer_winter_pairs_nozero.csv --cbc_drift lin --bbl $B/inits/bbl_adult_marray.npz --bbl_until 2024 --bbl_disease --cbc_include_holdout --drop_pseudozeros"
EXTRA="--natal $B/inits/nucal/natal_records_mayjul_enc_noapr_nativeadult.npz --natal_form cell --natal_t_offset 1"
echo "$(date +%T) LOCAL START $t cpu $CORES init $INIT" >> $C/local_tasks.log
env HOUFIN_AJ_MEMB_SAFE=1 TAKEOVER_CODE_ROOT=$CD AGE_MODEL_CONFIG=$L/ov.json SBX_DEVICE=cpu SBX_THREADS=8 SBX_CORES=$CORES nice -n 5 \
  systemd-run --user --scope -q -p MemoryMax=50G bash $W/research/bin/local_takeover_run.sh $CD/research/exp/invasion_sandbox/laplace_fit_diag.py $DATA0 $EXTRA --init $INIT --maxiter 3000 --out $L/run > $L/run.log 2>&1
rc=$?; echo "$(date +%T) LOCAL END $t rc $rc $(head -c 150 $L/run/result.json 2>/dev/null)" >> $C/local_tasks.log
[ -e $L/run/result.json ]
