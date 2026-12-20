# roll.sh (12-16): shared GPU lanes for the corrected-model arms. Any job (gpu-a100, gpu-a100-small, rolling gpu-a100-dev) sources
# this and runs `lane GPU`. A lane claims the next READY task in ORDER (mkdir lock), runs ONE segment until 5 min before the job's
# end (timeout -> the next job resumes from the last best_params via plan2.py), then rescans. HO is ready only when its F is done;
# screen arms (runs/jr/screen_ARM) never run HO. Crash with no best_params twice -> skipped (runs/jr/failed_TASK). STOP file stops.
B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; Q=$B/runs/cpuq; J=$B/runs/jr; SC=/scratch/07980/bwa386/houfin_cpuq/SCR
ORDER="MS85_F MS100_F SPL0_F AMP5_F AMP5C_F MIX_F NSH_F SD05_F BOTH_F MIX_HO NSH_HO SD05_HO BOTH_HO SPL0_HO AMP5_HO AMP5C_HO"
[ -f $J/order_extra ] && ORDER="$ORDER $(cat $J/order_extra)"
mkdir -p $J/locks
rlog(){ echo "$(date +%F_%T) $SLURM_JOB_ID $(hostname -s) gpu$G $*" >> $J/roll.log; }
blocked(){ local x=$1 a=${1%_*} s=${1##*_} t=04_SCR_KAJR_${1}_gpu      # permanently not runnable
  [ -e $Q/done/$t ] && return 0; [ -e $J/failed_$t ] && [ $(wc -l < $J/failed_$t) -ge 2 ] && return 0
  [ "$s" = HO ] && [ -e $J/screen_$a ] && return 0; [ -e $Q/tasks_gpu/$t.task ] || return 0; return 1; }
ready(){ local a=${1%_*} s=${1##*_}; blocked $1 && return 1
  [ "$s" = HO ] && { [ -e $Q/done/04_SCR_KAJR_${a}_F_gpu ] || return 1; }; return 0; }
remaining(){ local x; for x in $ORDER; do blocked $x || return 0; done; return 1; }
seg1(){ local x=$1 t=$2 left=$3
  ( OV=; INIT=; MAXIT=3000; RUNDIR=; PROG=; DATA=; EXTRA=; FIRST=; unset CODE; . $Q/tasks_gpu/$t.task
    if [ "${x##*_}" = HO ]; then Fd=$SC/04_SCR_KAJR_${x%_*}_F_gpu
      [ -e $Fd/final_best_params.npz ] || cp -p $(ls -d $Fd/seg[0-9]* | grep -v "\.log$" | sort -V | tail -1)/best_params.npz $Fd/final_best_params.npz; fi
    read st init mi seg tot < <(python3 $Q/plan2.py $RUNDIR $MAXIT $INIT)
    if [ "$st" = DONE ]; then touch $Q/done/$t; rlog "$t DONE ($tot it)"; exit 0; fi
    f=; [ "$seg" = "$RUNDIR/seg1" ] && f=$FIRST; mkdir -p $RUNDIR
    rlog "$t START $seg init $init maxiter $mi (done $tot) timeout $left"
    AGE_MODEL_CONFIG=$OV timeout -s TERM -k 60 $left $Q/gpu_run.sh $PROG $DATA $EXTRA $f --init $init --maxiter $mi --out $seg > $seg.log 2>&1
    rc=$?; rlog "$t END $seg rc $rc $(head -c 140 $seg/result.json 2>/dev/null)"
    if [ $rc -ne 0 ] && [ $rc -ne 124 ] && [ ! -e $seg/best_params.npz ]; then
      mv $seg $RUNDIR/aborted_$(basename $seg)_rc${rc}_$(date +%s); mv $seg.log $RUNDIR/aborted_$(basename $seg)_rc${rc}.log 2>/dev/null
      echo "$(date +%s) $seg rc $rc" >> $J/failed_$t; rlog "$t FAILED rc $rc"; fi
    read st init mi seg tot < <(python3 $Q/plan2.py $RUNDIR $MAXIT $INIT)
    [ "$st" = DONE ] && { touch $Q/done/$t; rlog "$t DONE ($tot it)"; [ -e $J/screen_${x%_*} ] && rlog "$t SCREEN result $(head -c 160 $(ls -d $RUNDIR/seg[0-9]* | grep -v "\.log$" | sort -V | tail -1)/result.json)"; }
    exit 0 ) }
lane(){ G=$1; export CUDA_VISIBLE_DEVICES=$1 XLA_PYTHON_CLIENT_MEM_FRACTION=.90
  local end=$(date -d "$(squeue -h -j $SLURM_JOB_ID -o %e)" +%s) x t got left
  rlog "lane up, job end $(date -d @$end +%T)"
  while [ ! -e $J/STOP ]; do
    left=$(( end - $(date +%s) - 300 )); [ $left -lt 600 ] && break
    got=
    for x in $ORDER; do t=04_SCR_KAJR_${x}_gpu; ready $x || continue
      mkdir $J/locks/$t 2>/dev/null || continue
      echo "$SLURM_JOB_ID $(hostname -s) gpu$G $(date +%s)" > $J/locks/$t/who; got=1
      seg1 $x $t $left; rm -rf $J/locks/$t; break; done
    if [ -z "$got" ]; then remaining || break; sleep 120; fi
  done; rlog "lane exit"; }
