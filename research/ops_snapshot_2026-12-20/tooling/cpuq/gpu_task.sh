#!/bin/bash
# gpu_task.sh TASK : run a CPU-pool task (runs/cpuq/tasks_gpu/TASK.task, moved out of the CPU queue) on a gpuq A100 slot, segment
# after segment (plan2.py resume) until done; writes cpuq/done/TASK like a CPU lane. Waits while a CPU lane still holds its claim.
export XLA_PYTHON_CLIENT_MEM_FRACTION=.45
B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; Q=$B/runs/cpuq; t=$1; tf=$Q/tasks_gpu/$t.task
if pgrep -u bwa386 -f "laplace_fit.py --hmc" >/dev/null; then echo "HMC on $(hostname -s); refusing"; exit 3; fi
B0=$B; DATA0="--range_absence $B/inits/range_absence_final.npz --specimens $B/inits/specimens_cache_collectors.npz --specimen_counts --native_viable $B/inits/native_viable_cells_eco.npz --native_viable_scale .05 --cbc_counts /work/07980/bwa386/ls6/houfin/research/grid54/inputs/cbc_early_20261110_rel1000/cbc_early.npz --cbc_count_mode latent --cbc_source bbl --cbc_bbl_pairs $B/inits/bbl_summer_winter_pairs_nozero.csv --cbc_drift lin --bbl $B/inits/bbl_adult_marray.npz --bbl_until 2024 --bbl_disease --cbc_include_holdout --drop_pseudozeros"
while [ -e $Q/claims/$t ]; do echo "$(date +%T) waiting for the CPU lane holding $t: $(cat $Q/claims/$t/who)"; sleep 120; done
OV=; INIT=; MAXIT=2500; RUNDIR=; PROG=$B/code/research/exp/invasion_sandbox/laplace_fit.py; DATA=$DATA0; EXTRA=; FIRST=; unset CODE; . $tf
for k in 1 2 3 4 5 6; do
  read st init mi seg tot < <(python3 $Q/plan2.py $RUNDIR $MAXIT $INIT)
  if [ "$st" = DONE ]; then touch $Q/done/$t; echo "$(date +%T) $(hostname -s) GPU $t DONE ($tot it, $seg)" | tee -a $Q/logs/lanes.log; exit 0; fi
  f=; [ "$seg" = "$RUNDIR/seg1" ] && f=$FIRST; mkdir -p $RUNDIR
  echo "$(date +%T) $(hostname -s) GPU $t START $seg init $init maxiter $mi (done $tot)" | tee -a $Q/logs/lanes.log
  AGE_MODEL_CONFIG=$OV $Q/gpu_run.sh $PROG $DATA $EXTRA $f --init $init --maxiter $mi --out $seg > $seg.log 2>&1
  rc=$?; echo "$(date +%T) $(hostname -s) GPU $t END $seg rc $rc $(head -c 160 $seg/result.json 2>/dev/null)" | tee -a $Q/logs/lanes.log
  if [ $rc -ne 0 ] && [ ! -e $seg/best_params.npz ]; then mv $seg $RUNDIR/aborted_gpu_$(basename $seg)_rc$rc; mv $seg.log $RUNDIR/aborted_gpu_$(basename $seg)_rc$rc.log; exit $rc; fi
done
