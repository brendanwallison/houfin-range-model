#!/bin/bash
# local_task_nlv.sh TASK CORES (11-20): claim a CPU-pool code_nleave task (claims/<t>/who = local), run it locally with the SAME data
# flags as lane.sh DATA0 (local /work mirror, md5-checked 11-20) + the task's EXTRA, scratchpad code_nleave (md5 = TACC for the
# patched files) and the local overlay copy; push the run to RUNDIR/seg100 + done marker on success.
t=$1; CORES=$2
SP=/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad; C=$SP/cpuq; CD=$SP/code_nleave
S="ssh -S /home/breallis/.ssh/cm-tacc"; H=bwa386@ls6.tacc.utexas.edu; B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; Q=$B/runs/cpuq
W=/mnt/c/Dev/houfin-range-model/.worktrees/route-variance; L=/mnt/e/Datasets/houfin/grid54/sandbox/LOCALRUN/$t; mkdir -p $L
$S $H "[ ! -e $Q/done/$t ] && mkdir $Q/claims/$t && echo \"local \$(date +%s)\" > $Q/claims/$t/who && cat $Q/tasks/$t.task" > $L/task.txt || { echo "$t taken or done"; exit 1; }
OV=$(grep ^OV= $L/task.txt | cut -d'"' -f2); INIT=$(grep ^INIT= $L/task.txt | cut -d'"' -f2); RUNDIR=$(grep ^RUNDIR= $L/task.txt | cut -d'"' -f2); EXTRA=$(grep ^EXTRA= $L/task.txt | cut -d'"' -f2)
cp $CD/ov/$(basename $OV) $L/ov.json || exit 1
rsync -a -e "$S" $H:$INIT $L/init.npz || exit 1
DATA0="--range_absence $B/inits/range_absence_final.npz --specimens $B/inits/specimens_cache_collectors.npz --specimen_counts --native_viable $B/inits/native_viable_cells_eco.npz --native_viable_scale .05 --cbc_counts /work/07980/bwa386/ls6/houfin/research/grid54/inputs/cbc_early_20261110_rel1000/cbc_early.npz --cbc_count_mode latent --cbc_source bbl --cbc_bbl_pairs $B/inits/bbl_summer_winter_pairs_nozero.csv --cbc_drift lin --bbl $B/inits/bbl_adult_marray.npz --bbl_until 2024 --bbl_disease --cbc_include_holdout --drop_pseudozeros"
echo "$(date +%T) LOCAL START $t cpu $CORES" >> $C/local_tasks.log
env HOUFIN_AJ_MEMB_SAFE=1 TAKEOVER_CODE_ROOT=$CD AGE_MODEL_CONFIG=$L/ov.json SBX_DEVICE=cpu SBX_THREADS=8 SBX_CORES=$CORES nice -n 5 \
  systemd-run --user --scope -q -p MemoryMax=50G bash $W/research/bin/local_takeover_run.sh $CD/research/exp/invasion_sandbox/laplace_fit_diag.py $DATA0 $EXTRA --init $L/init.npz --maxiter 3000 --out $L/run > $L/run.log 2>&1
rc=$?; echo "$(date +%T) LOCAL END $t rc $rc $(head -c 150 $L/run/result.json 2>/dev/null)" >> $C/local_tasks.log
[ -e $L/run/result.json ] || exit 3
$S $H "mkdir -p $RUNDIR" && rsync -a -e "$S" $L/run/ $H:$RUNDIR/seg100/ && $S $H "rm -rf $Q/claims/$t; touch $Q/done/$t"
