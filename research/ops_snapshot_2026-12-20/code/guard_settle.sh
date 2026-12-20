#!/bin/bash
# guard_settle.sh (login node, 11-19): requeue my a_00000 refits / screens when their slot dies. Fits checkpoint best_params every
# iteration and plan2.py resumes from the newest segment, so a requeue continues the work. Per task, every 5 min:
#   done -> skip; pending file present -> skip; running file whose host still has a RUNNING job of ours -> skip;
#   otherwise (slot gone): move the stale running file to withdrawn, clear claims_gpu/<task> and that host's mv locks, requeue.
B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; G=$B/runs/gpuq; Q=$B/runs/cpuq; LOG=$B/hmc/logs/guard_settle.log
FITS="PRIOR_on:prior_refit PRIOR_on_HO:prior_refit PRIOR_tight:prior_refit PRIOR_tight_HO:prior_refit COMBO_O2os:prior_refit COMBO_O2os_HO:prior_refit COMBO_consp:prior_refit COMBO_consp_HO:prior_refit ALLEE_a:r_refit ALLEE_b:r_refit ALLEE_a_HO:r_refit ALLEE_b_HO:r_refit"
SCREENS="allee:allee_x2,allee_x4 oracle1:Oid,O1r,O1s,O2r,O2s,O2or,O2os oracle2:O4id,O4ar,O4as,O4lr,O4ls,O2r4,O2s4"
end=$(( $(date +%s) + ${GUARD_HOURS:-30} * 3600 ))
echo "$(date '+%m-%d %T') guard start" >> $LOG
alive() { squeue -u bwa386 -h -t RUNNING -o '%N' | tr ',' '\n' | grep -qx "$1"; }
stale_running() {   # $1 = pattern; prints the running file if its host has no running job of ours
  for f in $(ls $G/running 2>/dev/null | grep -- "$1"); do h=$(echo $f | sed -E 's/.*\.sh\.([^.]+)\.a$/\1/'); alive $h || echo "$f $h"; done; }
while [ $(date +%s) -lt $end ]; do
  for e in $FITS; do t=${e%%:*}; pre=${e#*:}; pf=$G/pending/a_00000_${pre}_$t.sh
    [ -e $Q/done/$t ] && continue; ls $G/pending | grep -q -- "_$t.sh" && continue
    if ls $G/running | grep -q -- "_$t.sh"; then
      s=$(stale_running "_$t.sh"); [ -z "$s" ] && continue
      set -- $s; mv $G/running/$1 $G/withdrawn/$1.stale_$(date +%m%d%H%M); rm -rf $Q/claims_gpu/$t $G/mvlock_$2 $G/mvlock_$2_* $G/nodelock_$2
      printf '#!/bin/bash\nbash %s/mv_solo.sh %s\n' $G $t > $pf.tmp && mv $pf.tmp $pf
      echo "$(date '+%m-%d %T') $t: slot on $2 gone; cleared claim/locks; requeued" >> $LOG
    fi
  done
  for e in $SCREENS; do n=${e%%:*}; arms=${e#*:}; pf=$G/pending/a_00000_q_screen_$n.sh
    all=1; for a in ${arms//,/ }; do [ -s $B/runs/final/SETTLE_SCREEN/$a/done ] || all=0; done; [ $all = 1 ] && continue
    ls $G/pending | grep -q -- "q_screen_$n.sh" && continue
    if ls $G/running | grep -q -- "q_screen_$n.sh"; then
      s=$(stale_running "q_screen_$n.sh"); [ -z "$s" ] && continue
      set -- $s; cp $G/running/$1 $pf.tmp && mv $pf.tmp $pf; mv $G/running/$1 $G/withdrawn/$1.stale_$(date +%m%d%H%M)
      rm -rf $G/mvlock_$2 $G/mvlock_$2_*
      echo "$(date '+%m-%d %T') screen $n: slot on $2 gone; requeued (finished arms are skipped)" >> $LOG
    fi
  done
  sleep 300
done
echo "$(date '+%m-%d %T') guard end" >> $LOG
