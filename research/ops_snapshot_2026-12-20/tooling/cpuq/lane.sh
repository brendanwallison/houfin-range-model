#!/bin/bash
# lane.sh LANE CORES DEADLINE_EPOCH : one fit lane of the CPU pool. Claims tasks ($Q/tasks/*.task, sorted by name) atomically
# (mkdir $Q/claims/<task>), runs ONE segment (resume from the latest best_params via plan2.py) until done or the deadline,
# releases the claim, rescans. A task file is bash: OV= INIT= MAXIT= RUNDIR= [PROG=] [DATA=] [EXTRA=] [FIRST=] (FIRST only
# on segment 1, e.g. "--perturb .3 --seed 11").
Q=/work/07980/bwa386/ls6/houfin/research/takeover_claude/runs/cpuq; B=/work/07980/bwa386/ls6/houfin/research/takeover_claude
lane=$1; cores=$2; dl=$3; H=$(hostname -s)
DATA0="--range_absence $B/inits/range_absence_final.npz --specimens $B/inits/specimens_cache_collectors.npz --specimen_counts --native_viable $B/inits/native_viable_cells_eco.npz --native_viable_scale .05 --cbc_counts /work/07980/bwa386/ls6/houfin/research/grid54/inputs/cbc_early_20261110_rel1000/cbc_early.npz --cbc_count_mode latent --cbc_source bbl --cbc_bbl_pairs $B/inits/bbl_summer_winter_pairs_nozero.csv --cbc_drift lin --bbl $B/inits/bbl_adult_marray.npz --bbl_until 2024 --bbl_disease --cbc_include_holdout --drop_pseudozeros"
log() { echo "$(date +%T) $H lane$lane $*" >> $Q/logs/lanes.log; }
while [ $(( dl - $(date +%s) )) -gt 900 ] && [ ! -e $Q/STOP ]; do
  got=
  for tf in $(ls $Q/tasks/*.task 2>/dev/null | sort); do
    t=$(basename $tf .task); [ -e $Q/done/$t ] && continue
    [ -e $Q/failed_$t ] && [ $(wc -l < $Q/failed_$t) -ge 2 ] && continue   # crashed twice: leave for inspection
    mkdir $Q/claims/$t 2>/dev/null || continue
    echo "$SLURM_JOB_ID $H lane$lane $(date +%s)" > $Q/claims/$t/who
    OV=; INIT=; MAXIT=700; RUNDIR=; PROG=$B/code/research/exp/invasion_sandbox/laplace_fit.py; DATA=$DATA0; EXTRA=; FIRST=; RUNNER=$Q/cpu_run.sh
    unset CODE THR; . $tf
    read st init mi seg tot < <(python3 $Q/plan2.py $RUNDIR $MAXIT $INIT)
    if [ "$st" = DONE ]; then touch $Q/done/$t; log "$t DONE ($tot it, $seg)"; rm -rf $Q/claims/$t; got=1; continue; fi
    f=; [ "$seg" = "$RUNDIR/seg1" ] && f=$FIRST
    mkdir -p $RUNDIR; left=$(( dl - $(date +%s) - 60 ))
    log "$t START $seg cores $cores init $init maxiter $mi (done $tot) timeout $left $f"
    AGE_MODEL_CONFIG=$OV timeout $left taskset -c $cores $RUNNER $PROG $DATA $EXTRA $f --init $init --maxiter $mi --out $seg > $seg.log 2>&1
    rc=$?; log "$t END $seg rc $rc $(head -c 160 $seg/result.json 2>/dev/null)"
    # a crash (not timeout 124, not success) with no best_params: rename the segment so the next try starts clean
    if [ $rc -ne 0 ] && [ $rc -ne 124 ] && [ ! -e $seg/best_params.npz ]; then mv $seg $RUNDIR/aborted_$(basename $seg)_rc${rc}_$(date +%s); mv $seg.log $RUNDIR/aborted_$(basename $seg)_rc${rc}.log; echo "$(date +%s) $seg rc $rc" >> $Q/failed_$t; fi
    rm -rf $Q/claims/$t; got=1; break
  done
  [ -z "$got" ] && sleep 60
done
log "exit (deadline)"
