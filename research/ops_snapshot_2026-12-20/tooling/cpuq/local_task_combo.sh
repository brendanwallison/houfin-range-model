#!/bin/bash
# local_task.sh TASK DEV(gpu|cpu) CORES : run a TACC pool task locally (TACC has no free compute until ~16:20): pull its task file, overlay
# and init, localise paths, run laplace_fit_diag (code_diag mirror) to convergence, push the run as RUNDIR/segL1 + done marker so the
# readout keeper reads it out. Removes the task's pending GPU script on TACC first (renamed aborted_local_*).
t=$1; DEV=${2:-gpu}; CORES=${3:-0-7}; INIT_OVERRIDE=${4:-}
SP=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad; C=$SP/cpuq
S="ssh -S /home/breallis/.ssh/cm-tacc"; H=bwa386@ls6.tacc.utexas.edu; B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; Q=$B/runs/cpuq
W=/mnt/c/Dev/houfin-range-model/.worktrees/route-variance; CD=$SP/code_combo; L=/mnt/e/Datasets/houfin/grid54/sandbox/LOCALRUN/$t; mkdir -p $L
O=/mnt/e/Datasets/houfin/grid54/sandbox/ROUTEMARG
DATA0="--range_absence $O/range_absence_final.npz --specimens $O/specimens_cache_collectors.npz --specimen_counts --native_viable $O/native_viable_cells_eco.npz --native_viable_scale .05 --cbc_counts /home/breallis/houfin/work/houfin/research/grid54/inputs/cbc_early_20261110_rel1000/cbc_early.npz --cbc_count_mode latent --cbc_source bbl --cbc_bbl_pairs $O/bbl_summer_winter_pairs_nozero.csv --cbc_drift lin --bbl /mnt/e/Datasets/houfin/grid54/sandbox/R83_bbl/bbl_adult_marray.npz --bbl_until 2024 --bbl_disease --cbc_include_holdout --drop_pseudozeros"
$S $H "G=$B/runs/gpuq; for f in \$G/pending/*_$t.sh; do [ -e \$f ] && mv \$f \$G/aborted_local_\$(basename \$f); done; f=$Q/tasks_gpu/$t.task; [ -e \$f ] || f=$Q/tasks/$t.task; mkdir -p $Q/claims_gpu/$t; echo \"local \$(date +%s)\" > $Q/claims_gpu/$t/who; cat \$f" > $L/task.txt || exit 1
OV=$(grep ^OV= $L/task.txt | cut -d'"' -f2); INIT=$(grep ^INIT= $L/task.txt | cut -d'"' -f2); RUNDIR=$(grep ^RUNDIR= $L/task.txt | cut -d'"' -f2); EXTRA=$(grep ^EXTRA= $L/task.txt | cut -d'"' -f2)
grep -q '^DATA=' $L/task.txt && { echo "task has its own DATA (not supported locally)"; exit 2; }
rsync -a -e "$S" $H:$OV $L/ov_tacc.json || exit 1; if [ -n "$INIT_OVERRIDE" ]; then cp $INIT_OVERRIDE $L/init.npz; echo "init override $INIT_OVERRIDE" > $L/INIT_OVERRIDE.txt; else rsync -a -e "$S" $H:$INIT $L/init.npz || exit 1; fi
python3 $C/rd/mkov_local.py $L/ov_tacc.json $L/ov.json $L/ov_norel.json
for f in $L/ov.json $L/ov_norel.json; do sed -i -e "s#$B/../../research/grid54/inputs_shape/#/mnt/e/Datasets/houfin/grid54/inputs_shape/#g" -e "s#/work/07980/bwa386/ls6/houfin/research/grid54/inputs_shape/#/mnt/e/Datasets/houfin/grid54/inputs_shape/#g" -e "s#$B/inits/learnk/lk_table_cont.npz#/mnt/e/Datasets/houfin/grid54/sandbox/LEARNK/lk_table_cont.npz#g" -e "s#$B/code_combo/oracle_fields.npz#/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad/code_settle/oracle_fields.npz#g" -e "s#$B/inits/mv/hyde_log1p_land.npz#/mnt/e/Datasets/houfin/grid54/sandbox/MV/hyde_log1p_land.npz#g" $f; done
EXTRA=$(echo "$EXTRA" | sed "s#$B/inits/trough_cells_cecL1.npz#/mnt/e/Datasets/houfin/grid54/sandbox/ROUTEMARG/trough_cells_cecL1.npz#")
echo "$(date +%T) LOCAL START $t $DEV $CORES" >> $C/local_tasks.log
env TAKEOVER_CODE_ROOT=$CD AGE_MODEL_CONFIG=$L/ov.json SBX_DEVICE=$DEV SBX_MEM_FRACTION=.85 SBX_THREADS=24 SBX_CORES=$CORES nice -n 5 bash $W/research/bin/local_takeover_run.sh $CD/research/exp/invasion_sandbox/laplace_fit_diag.py $DATA0 $EXTRA --init $L/init.npz --maxiter 5000 --out $L/run > $L/run.log 2>&1
rc=$?; echo "$(date +%T) LOCAL END $t rc $rc $(head -c 150 $L/run/result.json 2>/dev/null)" >> $C/local_tasks.log
[ -e $L/run/result.json ] || exit 3
$S $H "mkdir -p $RUNDIR" && rsync -a -e "$S" $L/run/ $H:$RUNDIR/seg100/ && $S $H "rm -rf $Q/claims_gpu/$t; touch $Q/done/$t"
