#!/bin/bash
# lent_chain.sh (12-08): the mode refits on a GPU lent from the SMC. Runs task names from runs/final/lent_queue (one per line, top first)
# with gpu_task.sh at XLA memory fraction .90 (one fit per A100, as CAND2_F ran), one after another; idles while the queue is empty;
# on runs/final/lent_release it removes this node from runs/final/lent_nodes and exits (the SMC's next restart takes the GPU back).
B=/work/07980/bwa386/ls6/houfin/research/takeover_claude; F=$B/runs/final; Q=$B/runs/cpuq; me=$(hostname -s)
LOG=$F/lent_chain.log; log() { echo "$(date '+%m-%d %T') $me: $*" >> $LOG; }
sed 's/^export XLA_PYTHON_CLIENT_MEM_FRACTION=.45/export XLA_PYTHON_CLIENT_MEM_FRACTION=.90/' $Q/gpu_task.sh > $F/gpu_task_solo.sh
grep -q 'MEM_FRACTION=.90' $F/gpu_task_solo.sh || { log "solo runner patch failed"; exit 2; }
log "started (job ${SLURM_JOB_ID:-?})"
while true; do
  if [ -f $F/lent_release ]; then grep -vx "$me" $F/lent_nodes > $F/lent_nodes.tmp 2>/dev/null; mv $F/lent_nodes.tmp $F/lent_nodes; log "released; lent_nodes now: $(cat $F/lent_nodes | tr '\n' ' ')"; exit 0; fi
  t=$(head -1 $F/lent_queue 2>/dev/null)
  if [ -z "$t" ]; then sleep 60; continue; fi
  sed -i '1d' $F/lent_queue; log "START $t"
  bash $F/gpu_task_solo.sh $t >> $F/lent_${t}.out 2>&1; rc=$?
  log "END $t rc $rc"
done
